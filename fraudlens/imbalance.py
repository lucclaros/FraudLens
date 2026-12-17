"""Imbalanced-learning comparison under the Stage 5 protocol.

Logistic regression with the ``base`` preprocessor and the Stage 5
hyperparameters, on the same three temporal folds, under three strategies that
isolate one effect each (SMOTE is deliberately not part of this comparison):

* ``control``: no treatment (identical to ``logreg_base`` of Stage 5).
* ``class_weight_balanced``: ``class_weight="balanced"``, i.e. weights
  ``n / (2 * n_class)`` computed from the training rows of each fold.
* ``random_undersampling``: ``RandomUnderSampler`` with a fixed seed that keeps
  every Class 1 row and keeps ``10`` Class 0 rows per Class 1 row. The
  preprocessor is fitted on the original training rows; the sampler is applied
  only to the transformed training rows. Validation rows are never resampled.

Also runs the D-006 sensitivity analysis: the same predictions scored on all
validation rows and on the subset excluding records (Amount and V1..V28; Time and
Class excluded) that also occur in the fold's original training rows. The mask is
computed once per fold and shared by the three strategies.

Calibration and threshold selection are out of scope: the 0.5 threshold is a
fixed reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend; must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

from fraudlens.baselines import (
    LOGREG_PARAMS,
    METRIC_DEFINITIONS,
    MODEL_SPECS,
    THRESHOLD,
    BaselineError,
    _fmt,
    _r,
    _spread,
    build_model,
    check_class_coverage,
    evaluate_scores,
)
from fraudlens.ingestion import ValidationError
from fraudlens.preprocessing import (
    NegativeAmountError,
    build_preprocessor,
    split_features_target,
)
from fraudlens.reserve import RegisteredInputError
from fraudlens.validation import (
    DEFAULT_METADATA,
    FoldError,
    ProtocolError,
    check_outputs_do_not_overwrite_inputs,
    development_folds,
    training_match_mask,
    verify_manifest,
)

DEFAULT_OUTPUT_DIR = Path("artifacts/imbalance")
SEED = 42
NEGATIVES_PER_POSITIVE = 10
SAMPLING_RATIO = 1 / NEGATIVES_PER_POSITIVE  # minority / majority after sampling
PREPROCESSING = "base"
PRIMARY_METRIC = "average_precision"
CONTROL = "control"

FOLD_RESULTS_JSON = "fold_results.json"
FOLD_RESULTS_CSV = "fold_results.csv"
SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"
PLOT_FILE = "plots/pr_curves.png"
OUTPUT_NAMES = (
    FOLD_RESULTS_JSON,
    FOLD_RESULTS_CSV,
    SUMMARY_JSON,
    SUMMARY_MD,
    PLOT_FILE,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREADABLE = 2
EXIT_ATTENTION = 3  # non-convergence or a strategy not applicable to a fold

STRATEGIES = (CONTROL, "class_weight_balanced", "random_undersampling")

RATE_METRICS = (
    "average_precision",
    "ap_over_prevalence",
    "pr_auc_trapezoid",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "predicted_positive",
    "fp",
    "fn",
)


@dataclass(frozen=True)
class NotApplicable:
    reason: str


def undersampling_applicable(n_pos: int, n_neg: int) -> NotApplicable | None:
    """The 1:10 target needs at least ``10 * n_pos`` Class 0 rows to keep."""
    needed = NEGATIVES_PER_POSITIVE * n_pos
    if n_pos == 0:
        return NotApplicable("the training rows contain no Class 1")
    if n_neg < needed:
        return NotApplicable(
            f"only {n_neg} Class 0 rows for {n_pos} Class 1 rows; the 1:"
            f"{NEGATIVES_PER_POSITIVE} target needs at least {needed}"
        )
    return None


def build_strategy(strategy: str):
    """Return a new, unfitted estimator for ``strategy``."""
    if strategy == CONTROL:
        return build_model(MODEL_SPECS[1])  # exactly logreg_base of Stage 5
    if strategy == "class_weight_balanced":
        return Pipeline(
            [
                ("preprocess", build_preprocessor(PREPROCESSING)),
                (
                    "model",
                    LogisticRegression(**{**LOGREG_PARAMS, "class_weight": "balanced"}),
                ),
            ]
        )
    if strategy == "random_undersampling":
        # imbalanced-learn does not accept a nested Pipeline as an intermediate
        # step, so the preprocessor's own steps (guard, columns) are spliced in.
        return ImbPipeline(
            [
                *build_preprocessor(PREPROCESSING).steps,
                (
                    "sampler",
                    RandomUnderSampler(
                        sampling_strategy=SAMPLING_RATIO, random_state=SEED
                    ),
                ),
                ("model", LogisticRegression(**LOGREG_PARAMS)),
            ]
        )
    raise KeyError(strategy)


def _mask_hash(mask: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(mask.astype(bool)).tobytes()).hexdigest()


def _counts(y: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    pos = int(y.sum())
    return {"rows": len(y), "class_1": pos, "class_0": int(len(y) - pos)}


def _with_fp_fn(metrics: dict) -> dict:
    return {
        **metrics,
        "fp": metrics["confusion"]["fp"],
        "fn": metrics["confusion"]["fn"],
    }


EMPTY_SUBSET_REASON = (
    "0 validation rows remain: every validation row has Amount and V1..V28 "
    "values that also occur in the fold's original training rows, so the "
    "metrics on the excluded-matches subset are undefined (null). The full "
    "validation results are unaffected."
)


def _empty_metrics(threshold: float = THRESHOLD) -> dict:
    """Metrics of an empty subset: every undefined value is None, counts are 0.

    ``threshold`` is the decision threshold in use (recorded, not applied).
    """
    return {
        "validation_rows": 0,
        "validation_positives": 0,
        "prevalence": None,
        "average_precision": None,
        "ap_over_prevalence": None,
        "pr_auc_trapezoid": None,
        "roc_auc": None,
        "threshold": threshold,
        "predicted_positive": 0,
        "precision": None,
        "recall": None,
        "f1": None,
        "confusion": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        "fp": 0,
        "fn": 0,
    }


def run_fold(
    df: pd.DataFrame, fold, strategy: str, model_factory=build_strategy
) -> dict:
    """Fit ``strategy`` on the fold's training rows only and score validation."""
    X_train, y_train = split_features_target(df.iloc[fold.train_idx])
    X_val, y_val = split_features_target(df.iloc[fold.val_idx])
    before = _counts(y_train.to_numpy())
    mask = training_match_mask(df, fold)  # same for every strategy of this fold

    entry = {
        "strategy": strategy,
        "fold": fold.number,
        "applicable": True,
        "not_applicable_reason": None,
        "training_before": before,
        "training_after": before,
        "class_weights": {"0": 1.0, "1": 1.0},
        "validation": {**_counts(y_val.to_numpy()), "prevalence": _r(y_val.mean())},
    }
    if strategy == "random_undersampling":
        problem = undersampling_applicable(before["class_1"], before["class_0"])
        if problem is not None:
            entry.update(applicable=False, not_applicable_reason=problem.reason)
            return {
                "entry": entry,
                "scores": None,
                "y_val": y_val.to_numpy(),
                "mask": mask,
            }
    if strategy == "class_weight_balanced":
        weights = compute_class_weight(
            "balanced", classes=np.array([0, 1]), y=y_train.to_numpy()
        )
        entry["class_weights"] = {"0": _r(weights[0]), "1": _r(weights[1])}

    model = model_factory(strategy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(X_train, y_train)
            classes = list(model.classes_)
            scores = model.predict_proba(X_val)[:, classes.index(1)]
        except NegativeAmountError as exc:  # not expected for the base configuration
            raise BaselineError(
                f"strategy {strategy!r} cannot be applied to fold {fold.number}: {exc}"
            ) from exc

    if strategy == "random_undersampling":
        kept = model.named_steps["sampler"].sample_indices_
        after = _counts(y_train.to_numpy()[kept])
        entry["training_after"] = after
        entry["training_reduction_percent"] = _r(
            100 * (1 - after["rows"] / before["rows"])
        )
    n_iter = int(np.max(model.named_steps["model"].n_iter_))
    entry["convergence"] = {
        "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        and n_iter < LOGREG_PARAMS["max_iter"],
        "n_iter": n_iter,
    }

    y_array = y_val.to_numpy()
    full = _with_fp_fn(evaluate_scores(y_array, scores))
    kept_rows = ~mask
    if kept_rows.any():
        kept_metrics = _with_fp_fn(
            evaluate_scores(y_array[kept_rows], scores[kept_rows])
        )
        kept_note = None
    else:
        kept_metrics = _empty_metrics()
        kept_note = EMPTY_SUBSET_REASON
    sensitivity = {
        "mask_sha256": _mask_hash(mask),
        "excluded_rows": int(mask.sum()),
        "excluded_class_1": int(y_array[mask].sum()),
        "kept_rows": int(kept_rows.sum()),
        "kept_class_1": int(y_array[kept_rows].sum()),
        "excluding_training_matches_note": kept_note,
        "full": full,
        "excluding_training_matches": kept_metrics,
    }
    entry.update({**full, "sensitivity": sensitivity})
    return {"entry": entry, "scores": scores, "y_val": y_array, "mask": mask}


def run_all(df: pd.DataFrame, folds, model_factory=build_strategy):
    runs = [run_fold(df, f, s, model_factory) for s in STRATEGIES for f in folds]
    return [r["entry"] for r in runs], runs


# ----------------------------------------------------------------- summary


def _applicable(results: list[dict], strategy: str) -> list[dict]:
    return sorted(
        (r for r in results if r["strategy"] == strategy and r["applicable"]),
        key=lambda r: r["fold"],
    )


def summarize(results: list[dict]) -> dict:
    strategies = {}
    for strategy in STRATEGIES:
        rows = _applicable(results, strategy)
        strategies[strategy] = {
            "folds": [r["fold"] for r in rows],
            "metrics": {m: _spread([r[m] for r in rows]) for m in RATE_METRICS},
            "sensitivity_average_precision": {
                "all_validation_rows": _spread(
                    [r["sensitivity"]["full"]["average_precision"] for r in rows]
                ),
                "excluding_training_matches": _spread(
                    [
                        r["sensitivity"]["excluding_training_matches"][
                            "average_precision"
                        ]
                        for r in rows
                    ]
                ),
            },
        }
    control = {r["fold"]: r for r in _applicable(results, CONTROL)}
    comparison = {}
    for strategy in STRATEGIES[1:]:
        rows = _applicable(results, strategy)
        common = [r for r in rows if r["fold"] in control]

        def delta(metric, r):
            a, b = r[metric], control[r["fold"]][metric]
            return None if a is None or b is None else _r(a - b)

        ap = {r["fold"]: delta(PRIMARY_METRIC, r) for r in common}
        kept_ap = {
            r["fold"]: _r(
                r["sensitivity"]["excluding_training_matches"][PRIMARY_METRIC]
                - control[r["fold"]]["sensitivity"]["excluding_training_matches"][
                    PRIMARY_METRIC
                ]
            )
            for r in common
            if r["sensitivity"]["excluding_training_matches"][PRIMARY_METRIC]
            is not None
            and control[r["fold"]]["sensitivity"]["excluding_training_matches"][
                PRIMARY_METRIC
            ]
            is not None
        }
        defined = [d for d in ap.values() if d is not None]
        comparison[strategy] = {
            "reference": CONTROL,
            "folds_compared": [r["fold"] for r in common],
            "average_precision_delta_by_fold": ap,
            "average_precision_mean_delta": _r(np.mean(defined)) if defined else None,
            "folds_better_than_control": sum(d > 0 for d in defined),
            "folds_worse_than_control": sum(d < 0 for d in defined),
            "roc_auc_delta_by_fold": {r["fold"]: delta("roc_auc", r) for r in common},
            "threshold_0_5_delta_by_fold": {
                r["fold"]: {
                    "predicted_positive": r["predicted_positive"]
                    - control[r["fold"]]["predicted_positive"],
                    "fp": r["fp"] - control[r["fold"]]["fp"],
                    "fn": r["fn"] - control[r["fold"]]["fn"],
                    "precision": delta("precision", r),
                    "recall": delta("recall", r),
                    "f1": delta("f1", r),
                }
                for r in common
            },
            "average_precision_delta_by_fold_excluding_training_matches": kept_ap,
        }
    return {"strategies": strategies, "comparison_with_control": comparison}


def attention_items(results: list[dict]) -> list[dict]:
    items = []
    for r in results:
        if not r["applicable"]:
            items.append(
                {
                    "strategy": r["strategy"],
                    "fold": r["fold"],
                    "issue": "not applicable",
                    "detail": r["not_applicable_reason"],
                }
            )
        elif not r["convergence"]["converged"]:
            items.append(
                {
                    "strategy": r["strategy"],
                    "fold": r["fold"],
                    "issue": "did not converge",
                    "detail": f"n_iter {r['convergence']['n_iter']}",
                }
            )
    return items


def summary_markdown(report: dict, summary: dict) -> str:
    lines = [
        "# Imbalanced learning: three strategies on the temporal development folds",
        "",
        f"- Development SHA-256: `{report['development']['sha256']}`",
        (
            "- Logistic regression, `base` preprocessing, Stage 5 hyperparameters; "
            f"threshold {THRESHOLD} fixed (not tuned); primary metric Average Precision."
        ),
        (
            f"- Undersampling: seed {SEED}, 1 Class 1 : {NEGATIVES_PER_POSITIVE} Class 0, "
            "applied only to the transformed training rows."
        ),
        "",
        "| Strategy | AP mean | AP std | ROC-AUC | Precision@0.5 | Recall@0.5 | F1@0.5 | FP mean | FN mean |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary["strategies"].items():
        m = s["metrics"]
        lines.append(
            f"| {name} | {_fmt(m['average_precision']['mean'])} | "
            f"{_fmt(m['average_precision']['std'])} | {_fmt(m['roc_auc']['mean'])} | "
            f"{_fmt(m['precision']['mean'])} | {_fmt(m['recall']['mean'])} | "
            f"{_fmt(m['f1']['mean'])} | {_fmt(m['fp']['mean'], '.1f')} | "
            f"{_fmt(m['fn']['mean'], '.1f')} |"
        )
    lines += [
        "",
        "## Average Precision by fold (all validation rows)",
        "",
        "| Strategy | Fold 1 | Fold 2 | Fold 3 |",
        "|---|---|---|---|",
    ]
    for strategy in STRATEGIES:
        per = {r["fold"]: r for r in report["results"] if r["strategy"] == strategy}
        lines.append(
            f"| {strategy} | "
            + " | ".join(
                _fmt(per[k]["average_precision"]) if per[k]["applicable"] else "n/a"
                for k in (1, 2, 3)
            )
            + " |"
        )
    lines += [
        "",
        "## Threshold 0.5 by fold (FP / FN / predicted positives)",
        "",
        "| Strategy | Fold 1 | Fold 2 | Fold 3 |",
        "|---|---|---|---|",
    ]
    for strategy in STRATEGIES:
        per = {r["fold"]: r for r in report["results"] if r["strategy"] == strategy}
        lines.append(
            f"| {strategy} | "
            + " | ".join(
                f"{per[k]['fp']} / {per[k]['fn']} / {per[k]['predicted_positive']}"
                if per[k]["applicable"]
                else "n/a"
                for k in (1, 2, 3)
            )
            + " |"
        )
    lines += ["", "## Training sets", ""]
    for r in report["results"]:
        if r["strategy"] == "random_undersampling" and r["applicable"]:
            b, a = r["training_before"], r["training_after"]
            lines.append(
                f"- Undersampling fold {r['fold']}: {b['rows']} rows "
                f"({b['class_1']} Class 1) -> {a['rows']} rows ({a['class_1']} Class 1), "
                f"-{r['training_reduction_percent']:.2f}%"
            )
    for r in report["results"]:
        if r["strategy"] == "class_weight_balanced":
            lines.append(f"- Balanced weights fold {r['fold']}: {r['class_weights']}")
    lines += ["", "## Difference versus control", ""]
    for name, c in summary["comparison_with_control"].items():
        lines.append(
            f"- {name}: AP mean delta {_fmt(c['average_precision_mean_delta'], '+.4f')}, "
            f"better in {c['folds_better_than_control']}, worse in "
            f"{c['folds_worse_than_control']} of {len(c['folds_compared'])} folds "
            f"(by fold {c['average_precision_delta_by_fold']})"
        )
    lines += [
        "",
        "## Sensitivity (same predictions; excluding records seen in training)",
        "",
        "| Fold | Excluded rows | Kept rows | Kept Class 1 |",
        "|---|---|---|---|",
    ]
    for k, info in report["sensitivity_masks"].items():
        lines.append(
            f"| {k} | {info['excluded_rows']} | {info['kept_rows']} | {info['kept_class_1']} |"
        )
    for k, info in report["sensitivity_masks"].items():
        if info.get("note"):
            lines.append(f"\nFold {k}: {info['note']}")
    lines += ["", "| Strategy | AP all rows | AP excluding matches |", "|---|---|---|"]
    for name, s in summary["strategies"].items():
        sens = s["sensitivity_average_precision"]
        lines.append(
            f"| {name} | {_fmt(sens['all_validation_rows']['mean'])} | "
            f"{_fmt(sens['excluding_training_matches']['mean'])} |"
        )
    for item in report["attention"]:
        lines.append(f"\nATTENTION: {item}")
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------- plots


def plot_pr_curves(runs: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    colors = {
        CONTROL: "#4c78a8",
        "class_weight_balanced": "#e45756",
        "random_undersampling": "#54a24b",
    }
    for k, ax in enumerate(axes, start=1):
        prevalence = None
        for run in runs:
            entry = run["entry"]
            if entry["fold"] != k or run["scores"] is None:
                continue
            precision, recall, _ = precision_recall_curve(run["y_val"], run["scores"])
            ax.plot(
                recall,
                precision,
                drawstyle="steps-post",
                linewidth=1.4,
                color=colors[entry["strategy"]],
                label=f"{entry['strategy']} (AP {entry['average_precision']:.3f})",
            )
            prevalence = entry["validation"]["prevalence"]
        if prevalence is not None:
            ax.axhline(prevalence, color="black", linestyle=":", linewidth=0.8)
            ax.set_title(f"Fold {k} validation (prevalence {prevalence:.4f})")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Precision")
    fig.suptitle("Precision-recall curves by strategy (dotted = prevalence)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------- run


def _flat_rows(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {
            "strategy": r["strategy"],
            "fold": r["fold"],
            "applicable": r["applicable"],
            "train_rows_before": r["training_before"]["rows"],
            "train_class_1_before": r["training_before"]["class_1"],
            "train_rows_after": r["training_after"]["rows"],
            "train_class_1_after": r["training_after"]["class_1"],
            "weight_class_0": r["class_weights"]["0"],
            "weight_class_1": r["class_weights"]["1"],
        }
        if r["applicable"]:
            for m in (
                "prevalence",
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
                row[m] = r[m]
            row["tn"], row["tp"] = r["confusion"]["tn"], r["confusion"]["tp"]
            sens = r["sensitivity"]
            row["kept_rows"] = sens["kept_rows"]
            row["ap_excluding_training_matches"] = sens["excluding_training_matches"][
                "average_precision"
            ]
        rows.append(row)
    return pd.DataFrame(rows)


def generate(
    input_path: Path, metadata_path: Path, output_dir: Path
) -> tuple[dict, dict]:
    check_outputs_do_not_overwrite_inputs(
        input_path, metadata_path, output_dir, names=OUTPUT_NAMES
    )
    df, folds = development_folds(input_path, metadata_path)
    manifest = verify_manifest(metadata_path)  # the test file is only hashed
    check_class_coverage(df, folds)  # before fitting anything or writing output
    results, runs = run_all(df, folds)
    summary = summarize(results)

    masks, hashes = {}, {}
    for run in runs:
        e = run["entry"]
        hashes.setdefault(e["fold"], set()).add(_mask_hash(run["mask"]))
        masks[e["fold"]] = {
            "mask_sha256": _mask_hash(run["mask"]),
            "excluded_rows": int(run["mask"].sum()),
            "kept_rows": int((~run["mask"]).sum()),
            "kept_class_1": int(run["y_val"][~run["mask"]].sum()),
            "excluded_class_1": int(run["y_val"][run["mask"]].sum()),
            "note": None if (~run["mask"]).any() else EMPTY_SUBSET_REASON,
        }
    if any(len(v) != 1 for v in hashes.values()):
        raise ProtocolError("the sensitivity mask differs between strategies")

    report = {
        "schema_version": 1,
        "scope": "development partition only; the test set was only hashed",
        "development": manifest["development"],
        "test_integrity": {
            "sha256": manifest["test"]["sha256"],
            "matches_manifest": manifest["test"]["matches_manifest"],
        },
        "software": {
            "scikit_learn": sklearn.__version__,
            "imbalanced_learn": _imblearn_version(),
        },
        "protocol": {
            "preprocessing": PREPROCESSING,
            "logistic_regression": LOGREG_PARAMS,
            "threshold": THRESHOLD,
            "primary_metric": PRIMARY_METRIC,
            "undersampling": {
                "seed": SEED,
                "negatives_per_positive": NEGATIVES_PER_POSITIVE,
                "applied_to": "transformed training rows only",
            },
            "smote": "not part of this comparison",
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "sensitivity_masks": masks,
        "results": results,
        "attention": attention_items(results),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    dump = {"indent": 2, "sort_keys": True, "allow_nan": False}
    (output_dir / FOLD_RESULTS_JSON).write_text(
        json.dumps(report, **dump) + "\n", encoding="utf-8"
    )
    _flat_rows(results).to_csv(
        output_dir / FOLD_RESULTS_CSV, index=False, lineterminator="\n"
    )
    summary_doc = {"development_sha256": manifest["development"]["sha256"], **summary}
    (output_dir / SUMMARY_JSON).write_text(
        json.dumps(summary_doc, **dump) + "\n", encoding="utf-8"
    )
    (output_dir / SUMMARY_MD).write_text(
        summary_markdown(report, summary), encoding="utf-8"
    )
    plot_pr_curves(runs, output_dir / PLOT_FILE)
    return report, summary_doc


def _imblearn_version() -> str:
    import imblearn

    return imblearn.__version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.imbalance",
        description="Compare control, balanced class weights and random undersampling.",
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="the registered development partition"
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report, summary = generate(args.input, args.metadata, args.output_dir)
    except (
        RegisteredInputError,
        ValidationError,
        FoldError,
        ProtocolError,
        BaselineError,
    ) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc}: {exc.filename}", file=sys.stderr)
        return EXIT_UNREADABLE
    for name, s in summary["strategies"].items():
        m = s["metrics"]
        print(
            f"{name:<22} folds={s['folds']} AP mean={_fmt(m['average_precision']['mean'])} "
            f"std={_fmt(m['average_precision']['std'])} recall@0.5={_fmt(m['recall']['mean'])}"
        )
    print(f"Reports: {args.output_dir}")
    if report["attention"]:
        for item in report["attention"]:
            print(
                f"WARNING: {item['strategy']} fold {item['fold']}: {item['issue']} "
                f"({item['detail']})",
                file=sys.stderr,
            )
        return EXIT_ATTENTION
    print("OK: three strategies evaluated on the three folds, every fit converged")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
