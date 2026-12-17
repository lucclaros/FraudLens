"""Baseline models evaluated on the temporal development folds.

Models (no class weights, no resampling, no tuning):

* ``dummy_prior``: ``DummyClassifier(strategy="prior")``. Scores every row with
  the training prevalence, so it ranks nothing.
* ``logreg_<config>``: a new ``Pipeline`` per fold made of
  ``build_preprocessor(config)`` and a ``LogisticRegression`` with fixed
  hyperparameters: solver ``lbfgs``, pure L2 penalty, ``alpha=1.0`` (scikit-learn
  1.10 renamed the inverse strength ``C`` to ``alpha = 1 / C``, so this is the
  classic ``C=1.0``), ``max_iter=1000``, ``class_weight=None``. The three
  preprocessing configurations (``base``, ``no_time``, ``log_amount``) change one
  decision at a time with the estimator held fixed.

Every pipeline is fitted on the training rows of its fold only and scored on the
validation rows. The reserved test set is never read (at most its hash is
checked).

Metric definitions (see also ``METRIC_DEFINITIONS``): the primary comparison
metric is Average Precision.
"""

from __future__ import annotations

import argparse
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
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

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
    verify_manifest,
)

DEFAULT_OUTPUT_DIR = Path("artifacts/baselines")
THRESHOLD = 0.5
DECIMALS = 10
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

LOGREG_PARAMS = {
    "solver": "lbfgs",
    "alpha": 1.0,  # equivalent to the classic C = 1.0 (C is deprecated in 1.10)
    "l1_ratio": 0.0,  # pure L2 penalty
    "max_iter": 1000,
    "class_weight": None,
}
PRIMARY_METRIC = "average_precision"
REFERENCE_MODEL = "logreg_base"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREADABLE = 2
EXIT_NOT_CONVERGED = 3

METRIC_DEFINITIONS = {
    "prevalence": "Share of Class 1 among the validation rows.",
    "average_precision": (
        "Primary metric. Step-wise area under the precision-recall curve, "
        "sum_n (R_n - R_{n-1}) * P_n over the distinct score thresholds "
        "(sklearn average_precision_score). Constant scores give the prevalence."
    ),
    "pr_auc_trapezoid": (
        "Area under the precision-recall curve with linear (trapezoidal) "
        "interpolation between its points (sklearn auc on precision_recall_curve). "
        "It differs from average precision and is optimistic for few thresholds: "
        "constant scores give (1 + prevalence) / 2."
    ),
    "roc_auc": (
        "Probability that a random Class 1 row scores above a random Class 0 row, "
        "counting a tie as half a success (P(pos > neg) + 0.5 P(pos = neg)). It "
        "ranks pairs, so a high value can coexist with low precision when Class 1 "
        "is rare. Null when the validation rows contain a single class."
    ),
    "threshold": (
        f"Fixed reference threshold {THRESHOLD}: predicted positive when "
        "score >= 0.5. It is not tuned in this stage."
    ),
    "precision": (
        "TP / (TP + FP). Null (undefined, not zero) when there are no positive "
        "predictions; predicted_positive shows the count."
    ),
    "recall": "TP / (TP + FN). Null when the validation rows contain no Class 1.",
    "f1": (
        "2 TP / (2 TP + FP + FN), the harmonic mean of precision and recall; 0 when "
        "there are positives but none is found, null when TP, FP and FN are all 0."
    ),
    "confusion": "TN, FP, FN, TP at the reference threshold (Class 1 is positive).",
}


class BaselineError(Exception):
    """A baseline cannot be evaluated (an expected failure)."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str  # "dummy" or "logreg"
    preprocessing: str | None  # preprocessing configuration for logreg


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec("dummy_prior", "dummy", None),
    ModelSpec("logreg_base", "logreg", "base"),
    ModelSpec("logreg_no_time", "logreg", "no_time"),
    ModelSpec("logreg_log_amount", "logreg", "log_amount"),
]


def build_model(spec: ModelSpec):
    """Return a new, unfitted estimator for ``spec``."""
    if spec.kind == "dummy":
        return DummyClassifier(strategy="prior")
    return Pipeline(
        [
            ("preprocess", build_preprocessor(spec.preprocessing)),
            ("model", LogisticRegression(**LOGREG_PARAMS)),
        ]
    )


# ----------------------------------------------------------------- metrics


def _r(value):
    return None if value is None else round(float(value), DECIMALS)


def _binary_labels(y_true) -> np.ndarray:
    """Return integer labels after checking they are exactly 0 or 1."""
    try:
        raw = np.asarray(y_true, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true must be numeric labels 0 and 1") from exc
    if not np.isfinite(raw).all():
        raise ValueError("y_true must be finite (found NaN or infinite labels)")
    if not np.isin(raw, (0.0, 1.0)).all():
        raise ValueError("y_true must contain only the labels 0 and 1")
    return raw.astype(int)


def evaluate_scores(y_true, scores, threshold: float = THRESHOLD) -> dict:
    """Ranking metrics and threshold metrics for Class 1 scores."""
    y = _binary_labels(y_true)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError(
            "y_true and scores must be non-empty 1-D arrays of equal length"
        )
    if not np.isfinite(s).all():
        raise ValueError("scores must be finite")
    positives = int(y.sum())
    prevalence = positives / len(y)

    average_precision = pr_auc = roc = None
    if positives > 0:
        average_precision = average_precision_score(y, s)
        precision_curve, recall_curve, _ = precision_recall_curve(y, s)
        pr_auc = auc(recall_curve, precision_curve)
    if 0 < positives < len(y):
        roc = roc_auc_score(y, s)

    predicted = (s >= threshold).astype(int)
    tn, fp, fn, tp = (
        int(v) for v in confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    )
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    return {
        "validation_rows": len(y),
        "validation_positives": positives,
        "prevalence": _r(prevalence),
        "average_precision": _r(average_precision),
        "ap_over_prevalence": _r(average_precision / prevalence) if positives else None,
        "pr_auc_trapezoid": _r(pr_auc),
        "roc_auc": _r(roc),
        "threshold": threshold,
        "predicted_positive": tp + fp,
        "precision": _r(precision),
        "recall": _r(recall),
        "f1": _r(f1),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


# ------------------------------------------------------------------ folds


def check_class_coverage(df: pd.DataFrame, folds) -> None:
    """Raise ``BaselineError`` unless every window has both classes.

    Runs before any model is fitted so that nothing is trained or written when a
    window cannot support the metrics (fold, window and missing class are named).
    """
    problems = []
    for fold in folds:
        for window, idx in (("training", fold.train_idx), ("validation", fold.val_idx)):
            present = set(df["Class"].iloc[idx].astype(int).unique().tolist())
            problems.extend(
                f"fold {fold.number} {window} window has no Class {cls} rows"
                for cls in (0, 1)
                if cls not in present
            )
    if problems:
        raise BaselineError("; ".join(problems))


def run_fold(df: pd.DataFrame, fold, spec: ModelSpec, model_factory=build_model):
    """Fit a new model on the fold's training rows only; score the validation rows."""
    X_train, y_train = split_features_target(df.iloc[fold.train_idx])
    X_val, y_val = split_features_target(df.iloc[fold.val_idx])
    model = model_factory(spec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model.fit(X_train, y_train)
            classes = list(model.classes_)
            if 1 not in classes:
                raise BaselineError(
                    f"fold {fold.number} training rows contain no Class 1"
                )
            scores = model.predict_proba(X_val)[:, classes.index(1)]
        except NegativeAmountError as exc:
            raise BaselineError(
                f"model {spec.name!r} cannot be applied to fold {fold.number}: {exc}. "
                "Use a preprocessing configuration that accepts negative amounts"
            ) from exc

    convergence = {
        "applicable": spec.kind == "logreg",
        "converged": True,
        "n_iter": None,
    }
    if spec.kind == "logreg":
        n_iter = int(np.max(model.named_steps["model"].n_iter_))
        warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        convergence = {
            "applicable": True,
            "converged": not warned and n_iter < LOGREG_PARAMS["max_iter"],
            "n_iter": n_iter,
        }
    result = {
        "model": spec.name,
        "fold": fold.number,
        "preprocessing": spec.preprocessing,
        "train_rows": len(fold.train_idx),
        "train_prevalence": _r(float(y_train.mean())),
        **evaluate_scores(y_val, scores),
        "convergence": convergence,
    }
    return result, y_val.to_numpy(), scores


def run_all(df: pd.DataFrame, folds, specs=MODEL_SPECS, model_factory=build_model):
    results, curves = [], {}
    for spec in specs:
        for fold in folds:
            result, y_val, scores = run_fold(df, fold, spec, model_factory)
            results.append(result)
            curves[(spec.name, fold.number)] = (y_val, scores)
    return results, curves


# ----------------------------------------------------------------- summary

SUMMARY_METRICS = (
    "prevalence",
    "average_precision",
    "ap_over_prevalence",
    "pr_auc_trapezoid",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "predicted_positive",
)


def _spread(values: list) -> dict:
    defined = [v for v in values if v is not None]
    if not defined:
        return {
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "n_folds_defined": 0,
        }
    arr = np.asarray(defined, dtype=float)
    return {
        "mean": _r(arr.mean()),
        "std": _r(arr.std(ddof=1)) if len(arr) > 1 else None,
        "min": _r(arr.min()),
        "max": _r(arr.max()),
        "n_folds_defined": len(defined),
    }


def summarize(results: list[dict]) -> dict:
    """Mean and variability (sample std, ddof=1) across folds, plus gaps to base."""
    by_model: dict[str, list[dict]] = {}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)
    models = {}
    for name, rows in by_model.items():
        rows = sorted(rows, key=lambda r: r["fold"])
        models[name] = {
            "folds": [r["fold"] for r in rows],
            "metrics": {m: _spread([r[m] for r in rows]) for m in SUMMARY_METRICS},
            "confusion_total": {
                k: sum(r["confusion"][k] for r in rows)
                for k in ("tn", "fp", "fn", "tp")
            },
            "all_converged": all(r["convergence"]["converged"] for r in rows),
        }
    comparison = {}
    if REFERENCE_MODEL in by_model:
        base = {r["fold"]: r for r in by_model[REFERENCE_MODEL]}
        for name, rows in by_model.items():
            if name == REFERENCE_MODEL or not name.startswith("logreg_"):
                continue
            deltas = {
                r["fold"]: _r(r[PRIMARY_METRIC] - base[r["fold"]][PRIMARY_METRIC])
                for r in rows
            }
            comparison[name] = {
                "reference": REFERENCE_MODEL,
                "average_precision_delta_by_fold": deltas,
                "mean_delta": _r(np.mean(list(deltas.values()))),
                "folds_better_than_reference": sum(d > 0 for d in deltas.values()),
                "folds_worse_than_reference": sum(d < 0 for d in deltas.values()),
                "n_folds": len(deltas),
            }
    return {"models": models, "comparison_with_base": comparison}


def non_converged(results: list[dict]) -> list[dict]:
    return [
        {
            "model": r["model"],
            "fold": r["fold"],
            "preprocessing": r["preprocessing"],
            "n_iter": r["convergence"]["n_iter"],
        }
        for r in results
        if not r["convergence"]["converged"]
    ]


def _fmt(value, spec: str = ".4f") -> str:
    return "n/a" if value is None else format(value, spec)


def summary_markdown(report: dict, summary: dict) -> str:
    lines = [
        "# Baseline models: temporal development folds",
        "",
        f"- Development SHA-256: `{report['development']['sha256']}`",
        f"- Threshold reference: {THRESHOLD} (not tuned). Primary metric: Average Precision.",
        "- Mean and sample std (ddof=1) across the 3 folds.",
        "",
        (
            "| Model | AP mean | AP std | AP/prev. | ROC-AUC | PR trapezoid | Precision@0.5 | "
            "Recall@0.5 | F1@0.5 |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in summary["models"].items():
        x = m["metrics"]
        lines.append(
            f"| {name} | {_fmt(x['average_precision']['mean'])} | "
            f"{_fmt(x['average_precision']['std'])} | "
            f"{_fmt(x['ap_over_prevalence']['mean'], '.1f')} | "
            f"{_fmt(x['roc_auc']['mean'])} | {_fmt(x['pr_auc_trapezoid']['mean'])} | "
            f"{_fmt(x['precision']['mean'])} (defined in {x['precision']['n_folds_defined']}/3) | "
            f"{_fmt(x['recall']['mean'])} | {_fmt(x['f1']['mean'])} |"
        )
    lines += [
        "",
        "## Average Precision by fold",
        "",
        "| Model | Fold 1 | Fold 2 | Fold 3 |",
        "|---|---|---|---|",
    ]
    for name in summary["models"]:
        per = {r["fold"]: r for r in report["results"] if r["model"] == name}
        lines.append(
            f"| {name} | "
            + " | ".join(_fmt(per[k]["average_precision"]) for k in (1, 2, 3))
            + " |"
        )
    lines += ["", "## Difference in AP versus logreg_base", ""]
    for name, c in summary["comparison_with_base"].items():
        lines.append(
            f"- {name}: mean {_fmt(c['mean_delta'], '+.4f')}; better in "
            f"{c['folds_better_than_reference']}/{c['n_folds']} folds, worse in "
            f"{c['folds_worse_than_reference']}/{c['n_folds']} "
            f"(by fold: {c['average_precision_delta_by_fold']})"
        )
    for item in report["non_converged"]:
        lines.append(f"\nNOT CONVERGED: {item}")
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------- plots


def plot_pr_curves(curves: dict, results: list[dict], specs, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    colors = {
        "dummy_prior": "#999999",
        "logreg_base": "#4c78a8",
        "logreg_no_time": "#f58518",
        "logreg_log_amount": "#54a24b",
    }
    ap = {(r["model"], r["fold"]): r["average_precision"] for r in results}
    for k, ax in enumerate(axes, start=1):
        prevalence = None
        for spec in specs:
            y, s = curves[(spec.name, k)]
            precision, recall, _ = precision_recall_curve(y, s)
            ax.plot(
                recall,
                precision,
                drawstyle="steps-post",
                color=colors[spec.name],
                linewidth=1.4,
                label=f"{spec.name} (AP {ap[(spec.name, k)]:.3f})",
            )
            prevalence = float(np.mean(y))
        ax.axhline(prevalence, color="black", linestyle=":", linewidth=0.8)
        ax.set_title(f"Fold {k} validation (prevalence {prevalence:.4f})")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Precision")
    fig.suptitle(
        "Precision-recall curves, temporal development folds (dotted = prevalence)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------- run


def generate(
    input_path: Path, metadata_path: Path, output_dir: Path, specs=MODEL_SPECS
) -> tuple[dict, dict]:
    check_outputs_do_not_overwrite_inputs(
        input_path, metadata_path, output_dir, names=OUTPUT_NAMES
    )
    df, folds = development_folds(input_path, metadata_path)
    manifest = verify_manifest(metadata_path)  # the test file is only hashed
    check_class_coverage(df, folds)  # before fitting anything or writing output
    results, curves = run_all(df, folds, specs)
    summary = summarize(results)
    report = {
        "schema_version": 1,
        "scope": "development partition only; the test set was only hashed",
        "development": manifest["development"],
        "test_integrity": {
            "sha256": manifest["test"]["sha256"],
            "matches_manifest": manifest["test"]["matches_manifest"],
        },
        "software": {"scikit_learn": sklearn.__version__},
        "protocol": {
            "folds": [
                {
                    "fold": f.number,
                    "train_rows": len(f.train_idx),
                    "validation_rows": len(f.val_idx),
                }
                for f in folds
            ],
            "primary_metric": PRIMARY_METRIC,
            "threshold": THRESHOLD,
        },
        "models": {
            s.name: {
                "kind": s.kind,
                "preprocessing": s.preprocessing,
                "estimator": (
                    "DummyClassifier(strategy='prior')"
                    if s.kind == "dummy"
                    else {"LogisticRegression": LOGREG_PARAMS}
                ),
            }
            for s in specs
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "results": results,
        "non_converged": non_converged(results),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    dump = {"indent": 2, "sort_keys": True, "allow_nan": False}
    (output_dir / FOLD_RESULTS_JSON).write_text(
        json.dumps(report, **dump) + "\n", encoding="utf-8"
    )
    flat = pd.json_normalize(results, sep="_")
    flat.to_csv(output_dir / FOLD_RESULTS_CSV, index=False, lineterminator="\n")
    summary_doc = {
        "development_sha256": manifest["development"]["sha256"],
        "threshold": THRESHOLD,
        "primary_metric": PRIMARY_METRIC,
        "std_definition": "sample standard deviation (ddof=1) across folds",
        **summary,
    }
    (output_dir / SUMMARY_JSON).write_text(
        json.dumps(summary_doc, **dump) + "\n", encoding="utf-8"
    )
    (output_dir / SUMMARY_MD).write_text(
        summary_markdown(report, summary), encoding="utf-8"
    )
    plot_pr_curves(curves, results, specs, output_dir / PLOT_FILE)
    return report, summary_doc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.baselines",
        description="Evaluate the baseline models on the temporal development folds.",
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
    for name, m in summary["models"].items():
        ap = m["metrics"]["average_precision"]
        print(
            f"{name:<18} folds={m['folds']} AP mean={_fmt(ap['mean'])} "
            f"std={_fmt(ap['std'])} ROC-AUC mean={_fmt(m['metrics']['roc_auc']['mean'])}"
        )
    print(f"Reports: {args.output_dir}")
    if report["non_converged"]:
        for item in report["non_converged"]:
            print(
                f"WARNING: {item['model']} did not converge on fold {item['fold']} "
                f"(preprocessing {item['preprocessing']}, n_iter {item['n_iter']})",
                file=sys.stderr,
            )
        return EXIT_NOT_CONVERGED
    print("OK: every model has results on the three folds and every fit converged")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
