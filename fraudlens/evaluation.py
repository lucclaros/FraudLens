"""Threshold selection, fixed pipeline and final test evaluation (Stage 8).

Two separate commands:

``prepare`` never reads the reserved test file. It loads the Stage 7 selection and
its out-of-sample validation scores, verifies their provenance and content,
chooses the decision threshold that maximises F1 on those scores (rule
``score >= threshold``, ties go to the highest threshold), fits a new pipeline on
the whole registered development partition and saves the pipeline together with a
manifest (threshold, parameters, hashes) under ``artifacts/evaluation/``.

``evaluate`` uses the saved pipeline and threshold exactly as fixed. It verifies
them against the manifest and the reserved test file against the reservation
manifest, scores the test rows without fitting anything and writes the final
report. The test result is not used to adjust the pipeline or the threshold.

Scores are model scores, not calibrated probabilities.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend; must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, precision_recall_curve

from fraudlens.baselines import (
    LOGREG_PARAMS,
    METRIC_DEFINITIONS,
    THRESHOLD,
    BaselineError,
    _fmt,
    _r,
    _spread,
    evaluate_scores,
)
from fraudlens.imbalance import _empty_metrics, _imblearn_version
from fraudlens.ingestion import ValidationError, validate_csv
from fraudlens.preprocessing import split_features_target
from fraudlens.reserve import RegisteredInputError, sha256_file
from fraudlens.training import OUTPUT_NAMES as TRAINING_OUTPUTS
from fraudlens.training import (
    SELECTED_JSON,
    SelectionError,
    build_candidate,
    default_candidates,
    verify_oof_scores,
)
from fraudlens.validation import (
    _FEATURES_NO_TIME,
    DEFAULT_METADATA,
    FoldError,
    ProtocolError,
    check_outputs_do_not_overwrite_inputs,
    development_folds,
)

DEFAULT_TRAINING_DIR = Path("artifacts/training")
DEFAULT_OUTPUT_DIR = Path("artifacts/evaluation")

PIPELINE_FILE = "pipeline.joblib"
MANIFEST_FILE = "evaluation_manifest.json"
THRESHOLD_JSON = "threshold_selection.json"
THRESHOLD_MD = "threshold_selection.md"
PREPARE_OUTPUTS = (PIPELINE_FILE, MANIFEST_FILE, THRESHOLD_JSON, THRESHOLD_MD)
TEST_REPORT_JSON = "test_report.json"
TEST_REPORT_MD = "test_report.md"
TEST_PLOT = "plots/test_pr_curve.png"
EVALUATE_OUTPUTS = (TEST_REPORT_JSON, TEST_REPORT_MD, TEST_PLOT)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREADABLE = 2

CRITERION = (
    "F1 (2 TP / (2 TP + FP + FN)) on the pooled out-of-sample validation scores of "
    "the three folds. F1 is an educational criterion: there are no operational "
    "costs for a false positive or a false negative in this project."
)
RULE = "predict Class 1 when score >= threshold; ties in F1 go to the highest threshold"
CAVEATS = (
    (
        "The validation folds were also used to select the model, and the F1 reached "
        "while optimising the threshold is therefore optimistic: it serves to choose a "
        "configuration, not as a final estimate. The final estimate is the one-time "
        "test evaluation."
    ),
    (
        "The values are model scores, not calibrated probabilities. The threshold is a "
        "cut on the score scale of the selected model."
    ),
    (
        "The threshold is read from scores of models fitted on the shorter training "
        "windows of the folds and then applied to a pipeline fitted on the whole "
        "development partition, whose score scale may differ slightly."
    ),
    (
        "The three validation blocks hold few Class 1 rows (52, 102 and 52), so the "
        "chosen threshold is uncertain and varies by fold (see the per-fold optima)."
    ),
)


class EvaluationError(Exception):
    """Provenance, integrity or content of an input is not acceptable."""


# --------------------------------------------------------------- threshold


def choose_threshold(y, scores) -> dict:
    """Maximise F1 over the observed score values with the rule ``score >= t``.

    Ties in F1 are resolved to the highest threshold.
    """
    raw = np.asarray(y)
    try:
        s = np.asarray(scores, dtype=float)
    except (TypeError, ValueError):
        raise EvaluationError("scores must be numeric") from None
    if raw.shape != s.shape or raw.ndim != 1 or len(raw) == 0:
        raise EvaluationError("labels and scores must be non-empty 1-D arrays")
    # Validate before converting: int([0.25, 1.75]) would silently become [0, 1].
    if raw.dtype.kind not in "biuf" or not np.isin(raw, (0, 1)).all():
        raise EvaluationError("labels must be exactly 0 or 1 (Class 0 / Class 1)")
    labels = raw.astype(int)
    if not np.isfinite(s).all() or (s < 0).any() or (s > 1).any():
        raise EvaluationError("scores must be finite and within [0, 1]")
    positives = int(labels.sum())
    if positives == 0:
        raise EvaluationError("the scores contain no Class 1 rows; F1 is undefined")
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], labels[order]
    last = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])
    tp = np.cumsum(y_sorted)[last]
    fp = np.cumsum(1 - y_sorted)[last]
    fn = positives - tp
    thresholds = s_sorted[last]  # strictly decreasing
    f1 = 2 * tp / (2 * tp + fp + fn)
    best = int(np.argmax(f1))  # first maximum = highest threshold
    tied = np.flatnonzero(f1 == f1[best])
    return {
        "threshold": float(thresholds[best]),
        "f1": float(f1[best]),
        "precision": float(tp[best] / (tp[best] + fp[best])),
        "recall": float(tp[best] / positives),
        "tp": int(tp[best]),
        "fp": int(fp[best]),
        "fn": int(fn[best]),
        "thresholds_evaluated": len(thresholds),
        "tied_thresholds": len(tied),
        "lowest_tied_threshold": float(thresholds[tied.max()]),
    }


def _at(y, scores, threshold: float) -> dict:
    m = evaluate_scores(y, scores, threshold=threshold)
    return {
        "threshold": threshold,
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "predicted_positive": m["predicted_positive"],
        **m["confusion"],
    }


def threshold_comparison(table: pd.DataFrame, chosen: float) -> dict:
    """Metrics at the chosen threshold and at 0.5, pooled and by fold."""
    out = {}
    for label, t in (("chosen", chosen), ("reference_0_5", THRESHOLD)):
        by_fold = {
            str(k): _at(part["label"].to_numpy(), part["score"].to_numpy(), t)
            for k, part in table.groupby("fold")
        }
        out[label] = {
            "threshold": t,
            "pooled": _at(table["label"].to_numpy(), table["score"].to_numpy(), t),
            "by_fold": by_fold,
            "f1_across_folds": _spread([v["f1"] for v in by_fold.values()]),
        }
    return out


# ---------------------------------------------------- selection provenance


def _read_json(path: Path, what: str) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EvaluationError(f"{what} not found: {path}") from None
    except ValueError as exc:
        raise EvaluationError(f"{what} is not valid JSON: {path} ({exc})") from None


def load_selection(training_dir: Path, df: pd.DataFrame, folds, dev_sha: str) -> dict:
    """Load the Stage 7 selection and verify its provenance and content."""
    config = _read_json(training_dir / SELECTED_JSON, "selected configuration")
    try:
        name = config["selected_candidate"]
        oof = config["oof_scores"]
        recorded_dev = config["provenance"]["development"]["sha256"]
        params = config["estimator_parameters"]
        ap_by_fold = config["average_precision_by_fold"]
    except (KeyError, TypeError) as exc:
        raise EvaluationError(
            f"selected configuration is incomplete: missing {exc}"
        ) from None
    if recorded_dev != dev_sha:
        raise EvaluationError(
            "the selection was made on a different development partition "
            "(SHA-256 mismatch with the reservation manifest)"
        )
    candidates = {c.name: c for c in default_candidates()}
    candidate = candidates.get(name)
    if candidate is None:
        raise EvaluationError(
            f"selected candidate {name!r} is not a registered candidate"
        )
    if (
        candidate.params != params
        or candidate.family != config.get("family")
        or candidate.treatment != config.get("treatment")
    ):
        raise EvaluationError(
            f"the parameters of {name!r} in the selection differ from the registered candidate"
        )
    summary = _read_json(training_dir / "summary.json", "Stage 7 summary")
    if summary.get("selection", {}).get("selected") != name:
        raise EvaluationError(
            "summary.json selects a different candidate than selected_config.json"
        )

    scores_path = training_dir / oof["file"]
    if not scores_path.is_file():
        raise EvaluationError(f"out-of-sample scores not found: {scores_path}")
    if sha256_file(scores_path) != oof["sha256"]:
        raise EvaluationError(
            "the out-of-sample scores do not match the SHA-256 recorded in the selection"
        )
    table = pd.read_csv(scores_path)
    if len(table) != oof["rows"]:
        raise EvaluationError(
            "the out-of-sample scores have a different row count than recorded"
        )
    try:
        verify_oof_scores(df, folds, table)
    except ProtocolError as exc:
        raise EvaluationError(f"the out-of-sample scores are invalid: {exc}") from None
    for fold in folds:
        part = table[table["fold"] == fold.number]
        got = average_precision_score(part["label"], part["score"])
        if abs(got - ap_by_fold[str(fold.number)]) > 1e-8:
            raise EvaluationError(
                f"fold {fold.number}: the scores do not reproduce the recorded Average Precision"
            )
    return {
        "candidate": candidate,
        "config": config,
        "table": table,
        "selected_config_sha256": sha256_file(training_dir / SELECTED_JSON),
        "oof_sha256": oof["sha256"],
    }


# ------------------------------------------------------------------ prepare


def _json(path: Path, doc: dict) -> None:
    path.write_text(
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def threshold_markdown(doc: dict) -> str:
    c, ref = doc["comparison"]["chosen"], doc["comparison"]["reference_0_5"]
    t = doc["threshold"]
    lines = [
        "# Threshold selection (development only)",
        "",
        f"Candidate: `{doc['selected_candidate']}`. Criterion: {doc['criterion']}",
        "",
        f"Rule: {doc['rule']}.",
        "",
        (
            f"Chosen threshold: **{t['value']:.10f}** (pooled F1 {t['f1']:.4f}, "
            f"{t['thresholds_evaluated']} thresholds evaluated, "
            f"{t['tied_thresholds']} reaching the maximum)."
        ),
        "",
        "| Threshold | Scope | Precision | Recall | F1 | FP | FN |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, block in (("chosen", c), ("0.5", ref)):
        rows = [("pooled", block["pooled"])] + [
            (f"fold {k}", v) for k, v in block["by_fold"].items()
        ]
        for scope, m in rows:
            lines.append(
                f"| {label} ({block['threshold']:.4f}) | {scope} | {_fmt(m['precision'])} | "
                f"{_fmt(m['recall'])} | {_fmt(m['f1'])} | {m['fp']} | {m['fn']} |"
            )
    lines += ["", "Per-fold optimal thresholds (informational, not used):", ""]
    lines += [
        f"- fold {r['fold']}: threshold {r['threshold']:.6f}, F1 {r['f1']:.4f}"
        for r in doc["per_fold_optimum_informational"]
    ]
    lines += ["", "## Caveats", ""] + [f"- {x}" for x in doc["caveats"]] + [""]
    return "\n".join(lines)


def prepare(
    input_path: Path,
    metadata_path: Path,
    training_dir: Path,
    output_dir: Path,
) -> dict:
    """Choose the threshold and fit the pipeline. The test file is never opened."""
    check_outputs_do_not_overwrite_inputs(
        input_path,
        metadata_path,
        output_dir,
        names=PREPARE_OUTPUTS,
        extra_protected={
            f"Stage 7 file {name}": training_dir / name for name in TRAINING_OUTPUTS
        },
    )
    if (output_dir / TEST_REPORT_JSON).exists():
        raise EvaluationError(
            "a test report already exists here: the fixed pipeline was already "
            "evaluated and must not be replaced"
        )
    df, folds = development_folds(input_path, metadata_path)  # development only
    metadata = _read_json(metadata_path, "reservation manifest")
    dev_sha = metadata["development"]["sha256"]
    selection = load_selection(training_dir, df, folds, dev_sha)
    candidate, table = selection["candidate"], selection["table"]

    # --- threshold from the out-of-sample validation scores only
    chosen = choose_threshold(table["label"].to_numpy(), table["score"].to_numpy())
    comparison = threshold_comparison(table, chosen["threshold"])
    per_fold = []
    for k, part in table.groupby("fold"):
        best = choose_threshold(part["label"].to_numpy(), part["score"].to_numpy())
        per_fold.append(
            {"fold": int(k), "threshold": best["threshold"], "f1": _r(best["f1"])}
        )
    threshold_doc = {
        "schema_version": 1,
        "scope": "development partition only; the test set was not read",
        "selected_candidate": candidate.name,
        "criterion": CRITERION,
        "rule": RULE,
        "threshold": {
            "value": chosen["threshold"],
            "f1": _r(chosen["f1"]),
            "precision": _r(chosen["precision"]),
            "recall": _r(chosen["recall"]),
            "tp": chosen["tp"],
            "fp": chosen["fp"],
            "fn": chosen["fn"],
            "thresholds_evaluated": chosen["thresholds_evaluated"],
            "tied_thresholds": chosen["tied_thresholds"],
            "lowest_tied_threshold": chosen["lowest_tied_threshold"],
        },
        "comparison": comparison,
        "per_fold_optimum_informational": per_fold,
        "inputs": {
            "selected_config_sha256": selection["selected_config_sha256"],
            "oof_scores_sha256": selection["oof_sha256"],
            "development_sha256": dev_sha,
            "scores_rows": len(table),
        },
        "verification": [
            "selection made on the registered development partition (SHA-256)",
            "candidate and parameters equal the registered candidate",
            "scores file SHA-256 and row count equal the recorded ones",
            (
                "every score row belongs to its fold's validation rows, once, with the "
                "label of development.csv; scores are finite and within [0, 1]"
            ),
            "scores reproduce the recorded Average Precision of every fold",
        ],
        "caveats": list(CAVEATS),
        "metric_definitions": METRIC_DEFINITIONS,
    }

    # --- new pipeline fitted on the whole development partition
    X, y = split_features_target(df)
    pipeline = build_candidate(candidate)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(X, y)
    convergence = None
    if candidate.family == "logistic_regression":
        n_iter = int(np.max(pipeline.named_steps["model"].n_iter_))
        converged = (
            not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            and n_iter < LOGREG_PARAMS["max_iter"]
        )
        convergence = {"converged": converged, "n_iter": n_iter}
        if not converged:
            raise EvaluationError("the final logistic regression did not converge")

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_dir / PIPELINE_FILE)
    _json(output_dir / THRESHOLD_JSON, threshold_doc)
    (output_dir / THRESHOLD_MD).write_text(
        threshold_markdown(threshold_doc), encoding="utf-8"
    )
    manifest = {
        "schema_version": 1,
        "status": "pipeline and threshold fixed on the development partition; the test "
        "set had not been read when this manifest was written",
        "selected_candidate": candidate.name,
        "family": candidate.family,
        "treatment": candidate.treatment,
        "preprocessing": "base",
        "estimator_parameters": candidate.params,
        "threshold": {
            "value": chosen["threshold"],
            "rule": RULE,
            "criterion": "maximum pooled F1 on out-of-sample development validation scores",
        },
        "files": {
            "pipeline": {
                "file": PIPELINE_FILE,
                "sha256": sha256_file(output_dir / PIPELINE_FILE),
            },
            "threshold_selection": {
                "file": THRESHOLD_JSON,
                "sha256": sha256_file(output_dir / THRESHOLD_JSON),
            },
        },
        "inputs": threshold_doc["inputs"],
        "development": {
            "sha256": dev_sha,
            "rows": len(df),
            "class_1_rows": int(y.sum()),
            "convergence": convergence,
        },
        "test_expected": {
            "file": metadata["test"]["file"],
            "sha256": metadata["test"]["sha256"],
            "rows": metadata["test"]["rows"],
            "note": "copied from the reservation manifest; the test file was not opened",
        },
        "software": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "imbalanced_learn": _imblearn_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }
    _json(output_dir / MANIFEST_FILE, manifest)
    return {"manifest": manifest, "threshold": threshold_doc}


# ----------------------------------------------------------------- evaluate


def resolve_registered_test(input_path: Path, metadata_path: Path) -> Path:
    """Return the path if it is the reserved test set (path and SHA-256)."""
    metadata = _read_json(metadata_path, "reservation manifest")
    base = metadata_path.parent
    test = (base / metadata["test"]["file"]).resolve()
    dev = (base / metadata["development"]["file"]).resolve()
    given = input_path.resolve()
    if given == dev:
        raise RegisteredInputError(
            "the development partition is not the reserved test set"
        )
    if given != test:
        raise RegisteredInputError(
            "only the reserved test set is accepted "
            f"(expected {metadata['test']['file']} next to the reservation manifest)"
        )
    if not test.is_file():
        raise RegisteredInputError(f"reserved test set not found: {test}")
    if sha256_file(test) != metadata["test"]["sha256"]:
        raise RegisteredInputError(
            "the test file does not match the SHA-256 recorded in the reservation manifest"
        )
    return test


def verify_fixed_pipeline(model_dir: Path, metadata_path: Path | None) -> dict:
    """Check the manifest, pipeline file and threshold before anything is loaded.

    With ``metadata_path=None`` the comparison with the reservation manifest is
    skipped (used by the API when that file is not deployed); every other check runs.
    """
    manifest = _read_json(model_dir / MANIFEST_FILE, "evaluation manifest")
    try:
        files = manifest["files"]
        value = manifest["threshold"]["value"]
        expected = {
            "development": manifest["development"]["sha256"],
            "test": manifest["test_expected"]["sha256"],
        }
        recorded_software = manifest["software"]
    except (KeyError, TypeError) as exc:
        raise EvaluationError(
            f"evaluation manifest is incomplete: missing {exc}"
        ) from None
    if metadata_path is not None:
        metadata = _read_json(metadata_path, "reservation manifest")
        for part in ("development", "test"):
            if metadata[part]["sha256"] != expected[part]:
                raise EvaluationError(
                    f"the {part} partition of the reservation differs from the one "
                    "the pipeline was prepared with"
                )
    for key in ("pipeline", "threshold_selection"):
        path = model_dir / files[key]["file"]
        if not path.is_file():
            raise EvaluationError(f"{key} file not found: {path}")
        if sha256_file(path) != files[key]["sha256"]:
            raise EvaluationError(
                f"the {key} file was modified after preparation: {path.name}"
            )
    recorded = _read_json(
        model_dir / files["threshold_selection"]["file"], "threshold report"
    )
    if recorded["threshold"]["value"] != value:
        raise EvaluationError(
            "the threshold in the manifest differs from the threshold report"
        )
    if not isinstance(value, float) or not 0.0 <= value <= 1.0:
        raise EvaluationError("the manifest threshold is not a number within [0, 1]")
    for lib, current in (
        ("scikit_learn", sklearn.__version__),
        ("numpy", np.__version__),
    ):
        if recorded_software.get(lib) != current:
            raise EvaluationError(
                f"{lib} version differs from the one that saved the pipeline "
                f"({recorded_software.get(lib)} vs {current})"
            )
    return manifest


def development_match_mask(dev: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """True for test rows whose Amount and V1..V28 also occur in development."""
    keys = pd.concat(
        [dev[_FEATURES_NO_TIME], test[_FEATURES_NO_TIME]], ignore_index=True
    )
    ids = keys.groupby(_FEATURES_NO_TIME, sort=False).ngroup().to_numpy()
    return np.isin(ids[len(dev) :], np.unique(ids[: len(dev)]))


def plot_pr_curve(y, scores, threshold: float, prevalence: float, path: Path) -> None:
    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.plot(recall, precision, drawstyle="steps-post", linewidth=1.4, color="#4c78a8")
    ax.axhline(
        prevalence, color="black", linestyle=":", linewidth=0.8, label="prevalence"
    )
    for t, color, label in (
        (threshold, "#e45756", "fixed threshold"),
        (THRESHOLD, "#54a24b", "0.5 (reference)"),
    ):
        m = evaluate_scores(y, scores, threshold=t)
        if m["precision"] is not None and m["recall"] is not None:
            ax.scatter(
                [m["recall"]],
                [m["precision"]],
                color=color,
                zorder=3,
                label=f"{label} {t:.3f}",
            )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Reserved test set: precision-recall curve")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _tradeoff(m: dict, ref: dict) -> list[str]:
    positives = m["confusion"]["tp"] + m["confusion"]["fn"]
    lines = [
        (
            f"At the fixed threshold {m['threshold']:.6f} the pipeline flags "
            f"{m['predicted_positive']} transactions: it catches {m['confusion']['tp']} of "
            f"{positives} frauds (recall {_fmt(m['recall'])}) and raises "
            f"{m['confusion']['fp']} false alarms (precision {_fmt(m['precision'])}); "
            f"{m['confusion']['fn']} frauds are missed."
        )
    ]
    if m["confusion"]["tp"]:
        lines.append(
            f"That is about {m['confusion']['fp'] / m['confusion']['tp']:.2f} false positives "
            "per detected fraud."
        )
    lines.append(
        f"At the reference threshold 0.5 the counts are FP {ref['confusion']['fp']} and FN "
        f"{ref['confusion']['fn']} (recall {_fmt(ref['recall'])}, precision "
        f"{_fmt(ref['precision'])}). Raising the threshold removes false positives and "
        "adds false negatives; lowering it does the opposite. The curve shows that "
        "trade-off; the threshold itself was fixed before the test was read."
    )
    return lines


def final_report_markdown(report: dict) -> str:
    m = report["metrics"]
    lines = [
        "# Final evaluation on the reserved test set",
        "",
        (
            f"Candidate `{report['selected_candidate']}`, pipeline fitted on the whole development "
            f"partition, threshold {report['threshold']['value']:.10f} fixed before the test was "
            "read. These results are the final evaluation of the fixed configuration and were not "
            "used to adjust the pipeline or the threshold."
        ),
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Rows / Class 1 | {report['test']['rows']} / {m['validation_positives']} |",
        f"| Prevalence | {_fmt(m['prevalence'], '.6f')} |",
        f"| Average Precision | {_fmt(m['average_precision'])} |",
        f"| Average Precision / prevalence | {_fmt(m['ap_over_prevalence'], '.1f')} |",
        f"| ROC-AUC | {_fmt(m['roc_auc'])} |",
        f"| PR-AUC (trapezoid) | {_fmt(m['pr_auc_trapezoid'])} |",
        f"| Precision | {_fmt(m['precision'])} |",
        f"| Recall | {_fmt(m['recall'])} |",
        f"| F1 | {_fmt(m['f1'])} |",
        (
            f"| TN / FP / FN / TP | {m['confusion']['tn']} / {m['confusion']['fp']} / "
            f"{m['confusion']['fn']} / {m['confusion']['tp']} |"
        ),
        "",
        "## False positives versus false negatives",
        "",
        *report["tradeoff"],
        "",
        "## Development result for comparison",
        "",
        (
            f"Pooled development F1 at this threshold: {_fmt(report['development_reference']['f1'])} "
            "(optimistic: the folds also selected the model)."
        ),
        "",
        "## Limitations",
        "",
        *[f"- {x}" for x in report["limitations"]],
        "",
    ]
    return "\n".join(lines)


def evaluate(
    input_path: Path,
    metadata_path: Path,
    model_dir: Path,
    output_dir: Path,
) -> dict:
    """Score the reserved test set with the fixed pipeline and threshold."""
    check_outputs_do_not_overwrite_inputs(
        input_path,
        metadata_path,
        output_dir,
        names=EVALUATE_OUTPUTS,
        extra_protected={f"fixed {name}": model_dir / name for name in PREPARE_OUTPUTS},
    )
    if (output_dir / TEST_REPORT_JSON).exists():
        raise EvaluationError(
            "a test report already exists here; the test evaluation is not repeated in "
            "the same place (use another --output-dir to reproduce it)"
        )
    manifest = verify_fixed_pipeline(model_dir, metadata_path)
    test_path = resolve_registered_test(input_path, metadata_path)
    metadata = _read_json(metadata_path, "reservation manifest")
    dev_path = metadata_path.parent / metadata["development"]["file"]
    if sha256_file(dev_path) != manifest["development"]["sha256"]:
        raise EvaluationError(
            "the development partition does not match the prepared pipeline"
        )
    validate_csv(test_path)
    test = pd.read_csv(test_path)
    dev = pd.read_csv(dev_path)
    if len(test) != manifest["test_expected"]["rows"]:
        raise EvaluationError(
            "the test row count differs from the reservation manifest"
        )

    pipeline = joblib.load(model_dir / manifest["files"]["pipeline"]["file"])
    threshold = manifest["threshold"]["value"]
    X, y = split_features_target(test)
    classes = list(pipeline.classes_)
    scores = np.asarray(pipeline.predict_proba(X)[:, classes.index(1)], dtype=float)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise EvaluationError(
            "the pipeline produced scores outside [0, 1] or non-finite"
        )
    labels = y.to_numpy()

    metrics = evaluate_scores(labels, scores, threshold=threshold)
    reference = evaluate_scores(labels, scores, threshold=THRESHOLD)
    mask = development_match_mask(dev, test)
    kept = ~mask
    rest = (
        evaluate_scores(labels[kept], scores[kept], threshold=threshold)
        if kept.any()
        else _empty_metrics(threshold)  # 0 rows left: fixed threshold, null metrics
    )
    selection = _read_json(
        model_dir / manifest["files"]["threshold_selection"]["file"], "threshold report"
    )
    shared = {
        "rows": int(mask.sum()),
        "share_of_test_rows": _r(mask.mean()),
        "class_1_rows": int(labels[mask].sum()),
    }
    limitations = [
        (
            "The threshold and the model were chosen on three temporal validation blocks with "
            "52, 102 and 52 Class 1 rows; fold-to-fold variability of Average Precision and of "
            "the best threshold is large, so the test result is one realisation, not a guarantee."
        ),
        (
            f"{shared['rows']} test rows ({100 * shared['share_of_test_rows']:.2f}%) repeat the Amount "
            "and V1..V28 values of a development row (Time ignored). They may be repeated "
            "transactions or coincidences; the metrics without them are reported as a "
            "sensitivity check only."
        ),
        (
            "The test set is a single, more recent time window, so drift between windows is not "
            "separated from sampling noise; the test has too few frauds to give narrow intervals."
        ),
        (
            "The scores are not calibrated probabilities, and the threshold optimises F1, which "
            "assumes false positives and false negatives cost the same; real costs would move it."
        ),
        (
            "The features are anonymised PCA components from one public dataset; this is an "
            "educational prototype, not evidence of production performance."
        ),
    ]
    report = {
        "schema_version": 1,
        "scope": "final evaluation of the fixed configuration on the reserved test set",
        "selected_candidate": manifest["selected_candidate"],
        "threshold": manifest["threshold"],
        "test": {
            "file": test_path.name,
            "sha256": metadata["test"]["sha256"],
            "rows": len(test),
            "min_time": float(test["Time"].min()),
            "max_time": float(test["Time"].max()),
        },
        "pipeline_sha256": manifest["files"]["pipeline"]["sha256"],
        "development_sha256": manifest["development"]["sha256"],
        "software": manifest["software"],
        "metrics": {**metrics, "threshold_value": threshold},
        "reference_threshold_0_5": reference,
        "tradeoff": _tradeoff(metrics, reference),
        "development_reference": selection["comparison"]["chosen"]["pooled"],
        "repeated_records": {
            **shared,
            "compared_columns": "Amount, V1..V28 (Time and Class excluded)",
            "metrics_without_them_sensitivity_only": rest,
            **(
                {}
                if kept.any()
                else {
                    "metrics_note": "0 test rows remain: every test row repeats a "
                    "development record, so the metrics without them are undefined "
                    "(null); the counts are 0. The full test results are unaffected."
                }
            ),
        },
        "limitations": limitations,
        "metric_definitions": METRIC_DEFINITIONS,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _json(output_dir / TEST_REPORT_JSON, report)
    (output_dir / TEST_REPORT_MD).write_text(
        final_report_markdown(report), encoding="utf-8"
    )
    plot_pr_curve(
        labels, scores, threshold, metrics["prevalence"], output_dir / TEST_PLOT
    )
    return report


# ---------------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.evaluation",
        description="Stage 8: fix the threshold and pipeline, then evaluate the test set once.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser(
        "prepare", help="choose the threshold and fit the pipeline (no test)"
    )
    prep.add_argument(
        "--input", required=True, type=Path, help="registered development partition"
    )
    prep.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    prep.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING_DIR)
    prep.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ev = sub.add_parser(
        "evaluate", help="evaluate the fixed pipeline on the reserved test set"
    )
    ev.add_argument("--input", required=True, type=Path, help="the reserved test set")
    ev.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    ev.add_argument("--model-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ev.add_argument(
        "--output-dir", type=Path, default=None, help="default: --model-dir"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare(
                args.input, args.metadata, args.training_dir, args.output_dir
            )
            t = result["threshold"]["threshold"]
            c = result["threshold"]["comparison"]
            print(
                f"Candidate {result['manifest']['selected_candidate']}: threshold "
                f"{t['value']:.10f} (pooled development F1 {t['f1']:.4f}; at 0.5: "
                f"{c['reference_0_5']['pooled']['f1']:.4f})"
            )
            print(f"Prepared (test not read): {args.output_dir}")
        else:
            out = args.output_dir or args.model_dir
            report = evaluate(args.input, args.metadata, args.model_dir, out)
            m = report["metrics"]
            print(
                f"Test: AP {_fmt(m['average_precision'])} ROC-AUC {_fmt(m['roc_auc'])} "
                f"precision {_fmt(m['precision'])} recall {_fmt(m['recall'])} F1 {_fmt(m['f1'])} "
                f"FP {m['confusion']['fp']} FN {m['confusion']['fn']}"
            )
            print(f"Reports: {out}")
    except (
        RegisteredInputError,
        ValidationError,
        FoldError,
        ProtocolError,
        BaselineError,
        SelectionError,
        EvaluationError,
    ) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc}: {exc.filename}", file=sys.stderr)
        return EXIT_UNREADABLE
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
