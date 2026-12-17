"""Model training and comparison on the three temporal development folds (Stage 7).

Compares the Stage 6 references (``control``, balanced class weights, random
undersampling) with a small, pre-registered grid: logistic regression with
balanced class weights for ``alpha`` in {0.1, 1.0, 10.0} and Random Forest for
``max_depth`` in {8, 16}. Every candidate sees the same ``base`` preprocessor
inputs and the same validation rows. A new pipeline is built for every
candidate and fold; preprocessing, sampling and the estimator are fitted on the
fold's training rows only.

The candidate with the highest mean Average Precision over the three folds is
selected for Stage 8 (ties go to the simplest configuration by an explicit rule).
Its out-of-sample validation scores are saved with the fold, the row position in
``development.csv`` and the label. The 0.5 threshold is only a reference. No
calibration, threshold selection, final model or test evaluation happens here.

Run ``python -m fraudlens.training --input data/splits/development.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

from fraudlens.baselines import (
    LOGREG_PARAMS,
    METRIC_DEFINITIONS,
    THRESHOLD,
    BaselineError,
    _fmt,
    _r,
    _spread,
    check_class_coverage,
    evaluate_scores,
)
from fraudlens.imbalance import (
    CONTROL,
    NEGATIVES_PER_POSITIVE,
    RATE_METRICS,
    SEED,
    _counts,
    _imblearn_version,
    _with_fp_fn,
    build_strategy,
    undersampling_applicable,
)
from fraudlens.ingestion import ValidationError
from fraudlens.preprocessing import build_preprocessor, split_features_target
from fraudlens.reserve import RegisteredInputError, same_path
from fraudlens.validation import (
    DEFAULT_METADATA,
    FoldError,
    ProtocolError,
    check_outputs_do_not_overwrite_inputs,
    development_folds,
    verify_manifest,
)

DEFAULT_OUTPUT_DIR = Path("artifacts/training")
DEFAULT_REFERENCE_REPORT = Path("artifacts/imbalance/fold_results.json")
PREPROCESSING = "base"
PRIMARY_METRIC = "average_precision"
REFERENCE_CANDIDATE = "class_weight_balanced"  # Stage 6 reference for differences
N_FOLDS_REQUIRED = 3

TIE_DECIMALS = 4  # mean Average Precision values equal at this precision tie
SMALL_ADVANTAGE = 0.01  # mean Average Precision gain below this is called small

GRID_JSON = "candidate_grid.json"
FOLD_RESULTS_JSON = "fold_results.json"
FOLD_RESULTS_CSV = "fold_results.csv"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
SELECTED_JSON = "selected_config.json"
OOF_CSV = "selected_oof_scores.csv"
OUTPUT_NAMES = (
    GRID_JSON,
    FOLD_RESULTS_JSON,
    FOLD_RESULTS_CSV,
    SUMMARY_JSON,
    SUMMARY_MD,
    SELECTED_JSON,
    OOF_CSV,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREADABLE = 2
EXIT_ATTENTION = 3  # a candidate failed, did not converge or was not applicable

TIE_RULE = (
    f"Candidates whose mean Average Precision is equal at {TIE_DECIMALS} decimals "
    "tie. The simplest wins: lowest family rank (logistic regression before random "
    "forest), then lowest treatment rank (none, class weights, undersampling), then "
    "lowest capacity (logistic regression: larger alpha, that is stronger "
    "regularisation; random forest: smaller max_depth), then candidate name."
)
FAMILY_RANK = {"logistic_regression": 0, "random_forest": 1}
TREATMENT_RANK = {"none": 0, "class_weight_balanced": 1, "random_undersampling": 2}


class SelectionError(Exception):
    """No candidate has valid results in all three folds."""


# ------------------------------------------------------------- candidates


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str  # "logistic_regression" or "random_forest"
    treatment: str  # "none", "class_weight_balanced" or "random_undersampling"
    params: dict  # estimator hyperparameters that identify the configuration
    role: str  # "reference" (Stage 6) or "grid" (Stage 7)

    @property
    def fingerprint(self) -> str:
        return json.dumps(
            {"family": self.family, "treatment": self.treatment, "params": self.params},
            sort_keys=True,
        )

    @property
    def complexity(self) -> list:
        """Explicit simplicity key used only to break ties (smaller is simpler)."""
        if self.family == "logistic_regression":
            capacity = 1.0 / self.params["alpha"]
        else:
            capacity = float(self.params["max_depth"])
        return [
            FAMILY_RANK[self.family],
            TREATMENT_RANK[self.treatment],
            capacity,
            self.name,
        ]


def _logreg(alpha: float, class_weight) -> dict:
    return {**LOGREG_PARAMS, "alpha": alpha, "class_weight": class_weight}


def _forest(max_depth: int) -> dict:
    return {
        "n_estimators": 100,
        "max_depth": max_depth,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "random_state": SEED,
    }


def default_candidates() -> list[Candidate]:
    """The registered references and grid (references first)."""
    candidates = [
        Candidate(
            CONTROL, "logistic_regression", "none", _logreg(1.0, None), "reference"
        ),
        Candidate(
            REFERENCE_CANDIDATE,
            "logistic_regression",
            "class_weight_balanced",
            _logreg(1.0, "balanced"),
            "reference",
        ),
        Candidate(
            "random_undersampling",
            "logistic_regression",
            "random_undersampling",
            _logreg(1.0, None),
            "reference",
        ),
    ]
    candidates += [
        Candidate(
            f"logreg_balanced_alpha_{alpha}",
            "logistic_regression",
            "class_weight_balanced",
            _logreg(alpha, "balanced"),
            "grid",
        )
        for alpha in (0.1, 1.0, 10.0)
    ]
    candidates += [
        Candidate(
            f"rf_max_depth_{depth}",
            "random_forest",
            "class_weight_balanced",
            _forest(depth),
            "grid",
        )
        for depth in (8, 16)
    ]
    return candidates


def plan_runs(candidates: list[Candidate]) -> tuple[list[Candidate], dict[str, str]]:
    """Return the candidates to train and a map ``alias -> trained candidate name``.

    Candidates with the same configuration are trained once.
    """
    trained: dict[str, Candidate] = {}
    aliases: dict[str, str] = {}
    for candidate in candidates:
        first = trained.setdefault(candidate.fingerprint, candidate)
        if first is not candidate:
            aliases[candidate.name] = first.name
    return list(trained.values()), aliases


def build_candidate(candidate: Candidate):
    """Return a new, unfitted pipeline for ``candidate`` (never reused)."""
    if candidate.role == "reference":
        return build_strategy(candidate.name)  # exactly the Stage 6 pipeline
    if candidate.family == "logistic_regression":
        estimator = LogisticRegression(**candidate.params)
    else:
        estimator = RandomForestClassifier(**candidate.params, n_jobs=1)
    return Pipeline(
        [("preprocess", build_preprocessor(PREPROCESSING)), ("model", estimator)]
    )


def grid_document(candidates: list[Candidate], aliases: dict[str, str]) -> dict:
    return {
        "schema_version": 1,
        "registered_before_training": True,
        "preprocessing": PREPROCESSING,
        "primary_metric": PRIMARY_METRIC,
        "selection_rule": "highest mean Average Precision over the three folds; "
        "valid results in every fold are required",
        "tie_rule": TIE_RULE,
        "difference_reference": REFERENCE_CANDIDATE,
        "candidates": [
            {
                "name": c.name,
                "role": c.role,
                "family": c.family,
                "treatment": c.treatment,
                "params": c.params,
                "trained_as": aliases.get(c.name, c.name),
            }
            for c in candidates
        ],
    }


# ----------------------------------------------------------- fit and score


def _entry(candidate: Candidate, fold, before: dict, y_val: np.ndarray) -> dict:
    return {
        "candidate": candidate.name,
        "fold": fold.number,
        "status": "ok",
        "failure": None,
        "duplicate_of": None,
        "training_before": before,
        "training_after": before,
        "class_weights": {"0": 1.0, "1": 1.0},
        "validation": {**_counts(y_val), "prevalence": _r(y_val.mean())},
        "convergence": None,
    }


def run_fold(
    df: pd.DataFrame, fold, candidate: Candidate, factory=build_candidate
) -> tuple[dict, np.ndarray | None]:
    """Fit a new pipeline on the fold's training rows and score its validation rows."""
    X_train, y_train = split_features_target(df.iloc[fold.train_idx])
    X_val, y_val = split_features_target(df.iloc[fold.val_idx])
    y_train_array, y_array = y_train.to_numpy(), y_val.to_numpy()
    before = _counts(y_train_array)
    entry = _entry(candidate, fold, before, y_array)

    if candidate.treatment == "random_undersampling":
        problem = undersampling_applicable(before["class_1"], before["class_0"])
        if problem is not None:
            entry.update(status="not_applicable", failure=problem.reason)
            return entry, None
    if candidate.params.get("class_weight") == "balanced":
        weights = compute_class_weight(
            "balanced", classes=np.array([0, 1]), y=y_train_array
        )
        entry["class_weights"] = {"0": _r(weights[0]), "1": _r(weights[1])}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = factory(candidate)
            model.fit(X_train, y_train)
            classes = list(model.classes_)
            scores = np.asarray(
                model.predict_proba(X_val)[:, classes.index(1)], dtype=float
            )
            metrics = _with_fp_fn(evaluate_scores(y_array, scores))
        except Exception as exc:  # noqa: BLE001  a failed candidate must not stop the run
            entry.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
            return entry, None

    if candidate.treatment == "random_undersampling":
        kept = model.named_steps["sampler"].sample_indices_
        after = _counts(y_train_array[kept])
        entry["training_after"] = after
        entry["training_reduction_percent"] = _r(
            100 * (1 - after["rows"] / before["rows"])
        )
    if candidate.family == "logistic_regression":
        n_iter = int(np.max(model.named_steps["model"].n_iter_))
        converged = (
            not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            and n_iter < LOGREG_PARAMS["max_iter"]
        )
        entry["convergence"] = {"converged": converged, "n_iter": n_iter}
        if not converged:
            entry.update(
                status="not_converged",
                failure=f"logistic regression stopped after {n_iter} iterations "
                "without converging",
            )
    entry.update(metrics)  # kept for documentation even when not valid
    return entry, scores


def run_all(
    df: pd.DataFrame, folds, candidates: list[Candidate], factory=build_candidate
):
    """Train every unique configuration once; duplicates reuse its results."""
    to_train, aliases = plan_runs(candidates)
    results, scores = [], {}
    for candidate in to_train:
        for fold in folds:
            entry, fold_scores = run_fold(df, fold, candidate, factory)
            results.append(entry)
            scores[(candidate.name, fold.number)] = fold_scores
    for alias, source in aliases.items():
        for fold in folds:
            original = next(
                r
                for r in results
                if r["candidate"] == source and r["fold"] == fold.number
            )
            results.append({**original, "candidate": alias, "duplicate_of": source})
            scores[(alias, fold.number)] = scores[(source, fold.number)]
    order = {c.name: i for i, c in enumerate(candidates)}
    results.sort(key=lambda r: (order[r["candidate"]], r["fold"]))
    return results, scores, aliases


# ---------------------------------------------------------------- selection


def candidate_rows(
    candidates: list[Candidate], results: list[dict], n_folds: int
) -> list[dict]:
    """Per-candidate aggregates used for selection."""
    rows = []
    for candidate in candidates:
        mine = sorted(
            (r for r in results if r["candidate"] == candidate.name),
            key=lambda r: r["fold"],
        )
        problems = [
            f"fold {r['fold']}: {r['status']} ({r['failure']})"
            for r in mine
            if r["status"] != "ok"
        ]
        ok = [r for r in mine if r["status"] == "ok"]
        valid = len(ok) == n_folds and not problems
        ap = {r["fold"]: r[PRIMARY_METRIC] for r in ok}
        if valid and any(v is None for v in ap.values()):
            valid = False
            problems.append("Average Precision undefined in a fold")
        rows.append(
            {
                "candidate": candidate.name,
                "complexity": candidate.complexity,
                "valid": valid,
                "problems": problems,
                "ap_by_fold": ap,
                "mean_ap": _r(np.mean(list(ap.values()))) if valid else None,
            }
        )
    return rows


def select_candidate(rows: list[dict]) -> dict:
    """Pick the eligible candidate with the highest mean Average Precision."""
    eligible = [r for r in rows if r["valid"]]
    if not eligible:
        raise SelectionError(
            "no candidate has valid results in all three folds: "
            + "; ".join(f"{r['candidate']}: {r['problems']}" for r in rows)
        )
    ranking = sorted(
        eligible, key=lambda r: (-round(r["mean_ap"], TIE_DECIMALS), r["complexity"])
    )
    top = round(ranking[0]["mean_ap"], TIE_DECIMALS)
    tied = [r["candidate"] for r in ranking if round(r["mean_ap"], TIE_DECIMALS) == top]
    return {
        "criterion": "mean Average Precision over the three folds",
        "selected": ranking[0]["candidate"],
        "decided_by": "tie_break_simplicity"
        if len(tied) > 1
        else "mean_average_precision",
        "tied_candidates": tied,
        "tie_rule": TIE_RULE,
        "ranking": [
            {
                "rank": i + 1,
                "candidate": r["candidate"],
                "mean_average_precision": r["mean_ap"],
            }
            for i, r in enumerate(ranking)
        ],
        "ineligible": {r["candidate"]: r["problems"] for r in rows if not r["valid"]},
    }


def advantage_over(selected_ap: dict, reference_ap: dict | None) -> dict:
    """Describe the selected candidate's gain over the reference, by fold."""
    if reference_ap is None or set(reference_ap) != set(selected_ap):
        return {
            "available": False,
            "reason": "the reference has no valid result in every fold",
        }
    deltas = {k: _r(selected_ap[k] - reference_ap[k]) for k in sorted(selected_ap)}
    values = list(deltas.values())
    mean = float(np.mean(values))
    better = sum(v > 0 for v in values)
    without_best = float(np.mean(sorted(values)[:-1])) if len(values) > 1 else mean
    small = mean < SMALL_ADVANTAGE
    one_fold = mean > 0 and (better <= 1 or without_best <= 0)
    notes = []
    if mean <= 0:
        notes.append("the selected candidate does not beat the reference on average")
    elif small:
        notes.append(
            f"the mean gain {mean:+.4f} is below {SMALL_ADVANTAGE} Average Precision, "
            "so it is small"
        )
    if one_fold:
        notes.append(
            "the gain depends on a single fold: it is positive in "
            f"{better} of {len(values)} folds, and without the best fold the mean gain "
            f"is {without_best:+.4f}"
        )
    return {
        "available": True,
        "reference": REFERENCE_CANDIDATE,
        "delta_by_fold": deltas,
        "mean_delta": _r(mean),
        "folds_better": better,
        "mean_delta_without_best_fold": _r(without_best),
        "small_advantage": small,
        "depends_on_one_fold": one_fold,
        "notes": notes,
    }


# ------------------------------------------------------------------ summary


def _valid_rows(results: list[dict], name: str) -> list[dict]:
    return sorted(
        (r for r in results if r["candidate"] == name and r["status"] == "ok"),
        key=lambda r: r["fold"],
    )


def summarize(
    candidates: list[Candidate], results: list[dict], rows: list[dict]
) -> dict:
    reference = {r["fold"]: r for r in _valid_rows(results, REFERENCE_CANDIDATE)}
    per_candidate = {}
    for candidate, agg in zip(candidates, rows, strict=True):
        ok = _valid_rows(results, candidate.name)

        def delta(metric, r):
            a, b = r[metric], reference[r["fold"]][metric]
            return None if a is None or b is None else _r(a - b)

        common = [r for r in ok if r["fold"] in reference]
        per_candidate[candidate.name] = {
            "valid_in_all_folds": agg["valid"],
            "problems": agg["problems"],
            "folds": [r["fold"] for r in ok],
            "metrics": {m: _spread([r[m] for r in ok]) for m in RATE_METRICS},
            "difference_vs_reference": {
                "reference": REFERENCE_CANDIDATE,
                "folds_compared": [r["fold"] for r in common],
                "average_precision_by_fold": {
                    r["fold"]: delta(PRIMARY_METRIC, r) for r in common
                },
                "average_precision_mean": (
                    _r(np.mean([delta(PRIMARY_METRIC, r) for r in common]))
                    if len(common) == len(ok) == N_FOLDS_REQUIRED
                    and all(delta(PRIMARY_METRIC, r) is not None for r in common)
                    else None
                ),
                "roc_auc_by_fold": {r["fold"]: delta("roc_auc", r) for r in common},
                "threshold_0_5_by_fold": {
                    r["fold"]: {
                        "predicted_positive": r["predicted_positive"]
                        - reference[r["fold"]]["predicted_positive"],
                        "fp": r["fp"] - reference[r["fold"]]["fp"],
                        "fn": r["fn"] - reference[r["fold"]]["fn"],
                    }
                    for r in common
                },
            },
        }
    return per_candidate


def attention_items(results: list[dict]) -> list[dict]:
    return [
        {
            "candidate": r["candidate"],
            "fold": r["fold"],
            "issue": r["status"],
            "detail": r["failure"],
        }
        for r in results
        if r["status"] != "ok" and r["duplicate_of"] is None
    ]


# ------------------------------------------------------- reference check


def check_references(
    results: list[dict], reference_report: Path, development_sha256: str
) -> dict:
    """Confirm the Stage 6 references reproduce the Stage 6 artifact exactly."""
    if not reference_report.is_file():
        return {
            "status": "not_available",
            "detail": f"Stage 6 report not found: {reference_report}",
        }
    stage6 = json.loads(reference_report.read_text(encoding="utf-8"))
    if stage6.get("development", {}).get("sha256") != development_sha256:
        raise ProtocolError(
            "the Stage 6 report was made for a different development partition"
        )
    keys = (
        "average_precision",
        "pr_auc_trapezoid",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "confusion",
    )
    old = {(r["strategy"], r["fold"]): r for r in stage6["results"] if r["applicable"]}
    mismatches, compared = [], 0
    for r in results:
        if r["candidate"] not in (CONTROL, REFERENCE_CANDIDATE, "random_undersampling"):
            continue
        before = old.get((r["candidate"], r["fold"]))
        if before is None or r["status"] != "ok":
            mismatches.append(
                f"{r['candidate']} fold {r['fold']}: no comparable result"
            )
            continue
        for key in keys:
            compared += 1
            if r[key] != before[key]:
                mismatches.append(
                    f"{r['candidate']} fold {r['fold']} {key}: {r[key]} != {before[key]}"
                )
    if mismatches:
        raise ProtocolError(
            "the references do not reproduce the Stage 6 metrics: "
            + "; ".join(mismatches)
        )
    return {
        "status": "verified",
        "metrics_compared": compared,
        "source": reference_report.name,
    }


# ------------------------------------------------------- out-of-sample scores


def oof_table(folds, y: np.ndarray, scores: dict, name: str) -> pd.DataFrame:
    frames = [
        pd.DataFrame(
            {
                "fold": fold.number,
                "row_position": fold.val_idx,
                "label": y[fold.val_idx],
                "score": scores[(name, fold.number)],
            }
        )
        for fold in folds
    ]
    return pd.concat(frames, ignore_index=True)


def verify_oof_scores(df: pd.DataFrame, folds, table: pd.DataFrame) -> None:
    """Every score row must come from its fold's validation rows, once, with its label."""
    if list(table.columns) != ["fold", "row_position", "label", "score"]:
        raise ProtocolError("the score table has unexpected columns")
    if table["row_position"].duplicated().any():
        raise ProtocolError("a row position appears more than once in the score table")
    values = table["score"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ProtocolError("the score table contains non-finite scores")
    if (values < 0).any() or (values > 1).any():
        raise ProtocolError("the score table contains scores outside [0, 1]")
    labels = df["Class"].to_numpy()
    for fold in folds:
        part = table[table["fold"] == fold.number]
        if sorted(part["row_position"].tolist()) != sorted(fold.val_idx.tolist()):
            raise ProtocolError(
                f"fold {fold.number}: score rows are not exactly its validation rows"
            )
        if (part["label"].to_numpy() != labels[part["row_position"].to_numpy()]).any():
            raise ProtocolError(
                f"fold {fold.number}: a label differs from development.csv"
            )
    if len(table) != sum(len(f.val_idx) for f in folds):
        raise ProtocolError("the score table has rows outside the validation folds")


def load_oof_scores(path: Path, df: pd.DataFrame, folds) -> pd.DataFrame:
    """Read the saved scores and verify them against ``df`` and ``folds`` (for Stage 8)."""
    table = pd.read_csv(path)
    verify_oof_scores(df, folds, table)
    return table


def _write_oof(table: pd.DataFrame, path: Path) -> None:
    lines = ["fold,row_position,label,score"]
    lines += [
        f"{f},{p},{y},{s!r}"
        for f, p, y, s in zip(
            table["fold"].tolist(),
            table["row_position"].tolist(),
            table["label"].tolist(),
            table["score"].tolist(),
            strict=True,
        )
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# -------------------------------------------------------------------- output


def _flat_rows(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {
            "candidate": r["candidate"],
            "fold": r["fold"],
            "status": r["status"],
            "duplicate_of": r["duplicate_of"],
            "train_rows_before": r["training_before"]["rows"],
            "train_rows_after": r["training_after"]["rows"],
        }
        for m in (
            "average_precision",
            "pr_auc_trapezoid",
            "roc_auc",
            "precision",
            "recall",
            "f1",
            "predicted_positive",
            "fp",
            "fn",
        ):
            row[m] = r.get(m)
        rows.append(row)
    return pd.DataFrame(rows)


def summary_markdown(
    report: dict, summary: dict, selection: dict, advantage: dict
) -> str:
    lines = [
        "# Model comparison: temporal development folds",
        "",
        (
            f"Primary metric: Average Precision; selection by its mean over the three folds. "
            f"Threshold {THRESHOLD} is only a reference. Selection results belong to the "
            "development partition; the test set was not evaluated."
        ),
        "",
        f"Differences are versus `{REFERENCE_CANDIDATE}` (Stage 6).",
        "",
        "| Candidate | Valid | AP fold 1 | AP fold 2 | AP fold 3 | Mean | Std | Mean diff |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        ap = {r["fold"]: r for r in report["results"] if r["candidate"] == name}
        cells = [
            _fmt(ap[k].get(PRIMARY_METRIC) if ap[k]["status"] == "ok" else None)
            for k in (1, 2, 3)
        ]
        m = s["metrics"][PRIMARY_METRIC]
        lines.append(
            f"| {name} | {'yes' if s['valid_in_all_folds'] else 'NO'} | "
            + " | ".join(cells)
            + f" | {_fmt(m['mean'])} | {_fmt(m['std'])} | "
            f"{_fmt(s['difference_vs_reference']['average_precision_mean'], '+.4f')} |"
        )
    lines += [
        "",
        f"## Selected: `{selection['selected']}`",
        "",
        (
            f"Decided by: {selection['decided_by']}. Tied candidates: "
            f"{', '.join(selection['tied_candidates'])}."
        ),
        "",
        "Tie rule: " + selection["tie_rule"],
        "",
    ]
    if advantage.get("available"):
        lines.append(
            f"Mean gain over `{REFERENCE_CANDIDATE}`: {advantage['mean_delta']:+.4f} "
            f"(by fold {advantage['delta_by_fold']}); better in "
            f"{advantage['folds_better']} of {len(advantage['delta_by_fold'])} folds."
        )
        lines += [f"- NOTE: {n}" for n in advantage["notes"]]
    elif advantage.get("is_reference"):
        lines.append(
            f"The selected candidate is the reference `{REFERENCE_CANDIDATE}`."
        )
    else:
        lines.append(f"Advantage not available: {advantage.get('reason')}")
    lines += [
        "",
        "## Threshold 0.5 reference (means over valid folds)",
        "",
        "| Candidate | Precision | Recall | FP | FN |",
        "|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        m = s["metrics"]
        lines.append(
            f"| {name} | {_fmt(m['precision']['mean'])} | {_fmt(m['recall']['mean'])} | "
            f"{_fmt(m['fp']['mean'], '.1f')} | {_fmt(m['fn']['mean'], '.1f')} |"
        )
    if selection["ineligible"]:
        lines += ["", "## Ineligible candidates", ""]
        lines += [f"- {n}: {'; '.join(p)}" for n, p in selection["ineligible"].items()]
    lines += [
        "",
        f"Reference check against Stage 6: {report['reference_check']['status']}",
        "",
    ]
    return "\n".join(lines)


def generate(
    input_path: Path,
    metadata_path: Path,
    output_dir: Path,
    reference_report: Path = DEFAULT_REFERENCE_REPORT,
    candidates: list[Candidate] | None = None,
    factory=build_candidate,
) -> tuple[dict, dict]:
    check_outputs_do_not_overwrite_inputs(
        input_path, metadata_path, output_dir, names=OUTPUT_NAMES
    )
    for name in OUTPUT_NAMES:
        if same_path(reference_report, output_dir / name):
            raise ProtocolError("the Stage 6 reference report would be overwritten")
    df, folds = development_folds(input_path, metadata_path)
    manifest = verify_manifest(metadata_path)  # the test file is only hashed
    check_class_coverage(df, folds)  # before fitting anything or writing output

    candidates = candidates if candidates is not None else default_candidates()
    _, aliases = plan_runs(candidates)
    output_dir.mkdir(parents=True, exist_ok=True)
    dump = {"indent": 2, "sort_keys": True, "allow_nan": False}
    grid = grid_document(candidates, aliases)
    (output_dir / GRID_JSON).write_text(
        json.dumps(grid, **dump) + "\n", encoding="utf-8"
    )

    results, scores, aliases = run_all(df, folds, candidates, factory)
    reference_check = check_references(
        results, reference_report, manifest["development"]["sha256"]
    )
    rows = candidate_rows(candidates, results, len(folds))
    selection = select_candidate(rows)
    summary = summarize(candidates, results, rows)

    chosen = selection["selected"]
    by_name = {c.name: c for c in candidates}
    reference_ap = next(
        (
            r["ap_by_fold"]
            for r in rows
            if r["candidate"] == REFERENCE_CANDIDATE and r["valid"]
        ),
        None,
    )
    selected_ap = next(r["ap_by_fold"] for r in rows if r["candidate"] == chosen)
    advantage = (
        {"available": False, "is_reference": True}
        if chosen == REFERENCE_CANDIDATE
        else advantage_over(selected_ap, reference_ap)
    )

    table = oof_table(folds, df["Class"].to_numpy(), scores, chosen)
    verify_oof_scores(df, folds, table)
    _write_oof(table, output_dir / OOF_CSV)
    oof_sha = hashlib.sha256((output_dir / OOF_CSV).read_bytes()).hexdigest()

    software = {
        "scikit_learn": sklearn.__version__,
        "imbalanced_learn": _imblearn_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    report = {
        "schema_version": 1,
        "scope": "development partition only; the test set was only hashed",
        "development": manifest["development"],
        "test_integrity": {
            "sha256": manifest["test"]["sha256"],
            "matches_manifest": manifest["test"]["matches_manifest"],
        },
        "software": software,
        "grid": grid,
        "threshold": THRESHOLD,
        "metric_definitions": METRIC_DEFINITIONS,
        "reference_check": reference_check,
        "results": results,
        "attention": attention_items(results),
    }
    summary_doc = {
        "development_sha256": manifest["development"]["sha256"],
        "candidates": summary,
        "selection": selection,
        "advantage_vs_reference": advantage,
    }
    spec = by_name[chosen]
    selected_doc = {
        "schema_version": 1,
        "status": "selected on development validation folds only; not a final model, "
        "not calibrated, no operating threshold chosen; the test set was not evaluated",
        "selected_candidate": chosen,
        "trained_as": aliases.get(chosen, chosen),
        "family": spec.family,
        "treatment": spec.treatment,
        "preprocessing": PREPROCESSING,
        "estimator_parameters": spec.params,
        "undersampling": (
            {"seed": SEED, "negatives_per_positive": NEGATIVES_PER_POSITIVE}
            if spec.treatment == "random_undersampling"
            else None
        ),
        "selection": selection,
        "advantage_vs_reference": advantage,
        "metrics": summary[chosen]["metrics"],
        "average_precision_by_fold": selected_ap,
        "provenance": {
            "development": manifest["development"],
            "test_integrity": report["test_integrity"],
            "cutoff_time": manifest["cutoff_time"],
            "folds": [
                {
                    "fold": f.number,
                    "train_rows": len(f.train_idx),
                    "validation_rows": len(f.val_idx),
                    "validation_row_positions": [
                        int(f.val_idx.min()),
                        int(f.val_idx.max()),
                    ],
                    "validation_time_range": [
                        float(df["Time"].iloc[f.val_idx].min()),
                        float(df["Time"].iloc[f.val_idx].max()),
                    ],
                }
                for f in folds
            ],
            "software": software,
        },
        "oof_scores": {
            "file": OOF_CSV,
            "rows": len(table),
            "sha256": oof_sha,
            "columns": ["fold", "row_position", "label", "score"],
            "row_position": "0-based data row position in development.csv (header excluded)",
            "scope": "out-of-sample validation rows of the three folds only; the first "
            "training block is never scored",
        },
    }
    for name, doc in (
        (FOLD_RESULTS_JSON, report),
        (SUMMARY_JSON, summary_doc),
        (SELECTED_JSON, selected_doc),
    ):
        (output_dir / name).write_text(json.dumps(doc, **dump) + "\n", encoding="utf-8")
    _flat_rows(results).to_csv(
        output_dir / FOLD_RESULTS_CSV, index=False, lineterminator="\n"
    )
    (output_dir / SUMMARY_MD).write_text(
        summary_markdown(report, summary, selection, advantage), encoding="utf-8"
    )
    return report, summary_doc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.training",
        description="Compare the registered candidates and select one for Stage 8.",
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="the registered development partition"
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reference-report",
        type=Path,
        default=DEFAULT_REFERENCE_REPORT,
        help="Stage 6 fold_results.json used to confirm the references",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report, summary = generate(
            args.input, args.metadata, args.output_dir, args.reference_report
        )
    except (
        RegisteredInputError,
        ValidationError,
        FoldError,
        ProtocolError,
        BaselineError,
        SelectionError,
    ) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc}: {exc.filename}", file=sys.stderr)
        return EXIT_UNREADABLE
    for name, s in summary["candidates"].items():
        m = s["metrics"][PRIMARY_METRIC]
        flag = "" if s["valid_in_all_folds"] else "  [INVALID]"
        print(f"{name:<28} AP mean={_fmt(m['mean'])} std={_fmt(m['std'])}{flag}")
    sel = summary["selection"]
    print(f"Selected: {sel['selected']} (decided by {sel['decided_by']})")
    print(f"Reference check: {report['reference_check']['status']}")
    print(f"Reports: {args.output_dir}")
    if report["attention"]:
        for item in report["attention"]:
            print(
                f"WARNING: {item['candidate']} fold {item['fold']}: {item['issue']} "
                f"({item['detail']})",
                file=sys.stderr,
            )
        return EXIT_ATTENTION
    print("OK: every candidate has valid results in the three folds")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
