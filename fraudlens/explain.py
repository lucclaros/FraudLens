"""SHAP explanations of the saved Random Forest score (Stage 9).

Explains the Class 1 score of the pipeline fixed in Stage 8. Only the registered
development partition is read: the reserved test file is never opened and nothing
is retrained. The pipeline and the development file are verified against their
recorded SHA-256 before they are used.

The inputs are transformed with the saved preprocessor, so the contributions are
aligned with its output names. ``shap.TreeExplainer`` uses the interventional
method with a reproducible background sample of development rows; the base value
is the mean score of that background. Every explanation is checked: base value
plus the sum of contributions must equal the model score within an explicit
tolerance.

SHAP values are attributions of the model's score, not causes of fraud. The scores
are not calibrated probabilities.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend; must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from fraudlens.baselines import THRESHOLD, _r
from fraudlens.evaluation import (
    DEFAULT_OUTPUT_DIR as DEFAULT_MODEL_DIR,
)
from fraudlens.evaluation import (
    EVALUATE_OUTPUTS,
    PREPARE_OUTPUTS,
    EvaluationError,
    verify_fixed_pipeline,
)
from fraudlens.ingestion import ValidationError, validate_csv
from fraudlens.preprocessing import split_features_target
from fraudlens.reserve import (
    RegisteredInputError,
    resolve_registered_development,
    sha256_file,
)
from fraudlens.validation import (
    DEFAULT_METADATA,
    ProtocolError,
    check_outputs_do_not_overwrite_inputs,
)

DEFAULT_OUTPUT_DIR = Path("artifacts/explainability")
SEED = 42
BACKGROUND_SIZE = 100
SAMPLE_SIZE = 2000
FRAUD_SAMPLE_SIZE = 200
RECONSTRUCTION_TOLERANCE = 1e-6  # |base value + sum(contributions) - score|
TOP_FEATURES_PLOTTED = 8

REPORT_JSON = "explanation_report.json"
REPORT_MD = "explanation_report.md"
GLOBAL_CSV = "global_importance.csv"
LOCAL_JSON = "local_explanations.json"
GLOBAL_PLOT = "plots/global_importance.png"
LOCAL_PLOT = "plots/local_explanations.png"
OUTPUT_NAMES = (REPORT_JSON, REPORT_MD, GLOBAL_CSV, LOCAL_JSON, GLOBAL_PLOT, LOCAL_PLOT)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREADABLE = 2

EXPECTED_FEATURES = ["Time", "Amount", *[f"V{k}" for k in range(1, 29)]]
FEATURE_NOTES = {
    "Time": "seconds since the first transaction of the dataset",
    "Amount": "transaction amount",
    **{
        f"V{k}": "anonymised PCA component; its meaning is not published"
        for k in range(1, 29)
    },
}


def build_caveats(seed: int, background_rows: int) -> list[str]:
    """Interpretation notes; the reference set is described as it was run."""
    return [
        (
            "SHAP values attribute the model's score to its inputs. They describe how this "
            "Random Forest behaves, not what causes fraud: a large contribution means the "
            "feature moved the score, not that it explains why a fraud happened."
        ),
        (
            "V1 to V28 are anonymised PCA components of the original card data. Their "
            "meaning is not published, so no business interpretation of a component is "
            "claimed. Time and Amount are the only original variables."
        ),
        (
            "The scores are model scores, not calibrated probabilities, and so are the "
            "contributions (they sum to the score). The decision at the threshold is a cut "
            "on that score scale."
        ),
        (
            "The pipeline was fitted on the whole development partition, so every row "
            "explained here is a training row of the saved model: its score is in-sample "
            "and says nothing about performance (the test evaluation is the final one)."
        ),
        (
            "Interventional SHAP depends on the background sample (here "
            f"{background_rows} development rows, seed {seed}); the base value is the mean "
            "score of that sample, which is much lower than a typical flagged score because "
            "frauds are rare."
        ),
        (
            "Mean |SHAP| measures how much a feature moves scores on average, not the "
            "direction of the effect; correlated features share credit."
        ),
    ]


class ExplainError(Exception):
    """An input is not acceptable or an explanation fails its own check."""


def validate_options(
    seed: int, background_size: int, sample_size: int, fraud_sample_size: int
) -> None:
    """Reject unusable sizes and seeds before anything is loaded or written."""
    for name, value, minimum in (
        ("--seed", seed, 0),
        ("--background-size", background_size, 1),
        ("--sample-size", sample_size, 1),
        ("fraud_sample_size", fraud_sample_size, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise ExplainError(f"{name} must be an integer, got {value!r}")
        if value < minimum:
            kind = (
                "a positive integer (>= 1)"
                if minimum
                else "a non-negative integer (>= 0)"
            )
            raise ExplainError(f"{name} must be {kind}, got {value}")


# ------------------------------------------------------------ computations


def feature_names(preprocessor) -> list[str]:
    names = [str(n) for n in preprocessor.get_feature_names_out()]
    if names != EXPECTED_FEATURES:
        raise ExplainError(
            f"the saved preprocessor outputs {names}, expected {EXPECTED_FEATURES}"
        )
    return names


def class_1_contributions(
    explainer, X: np.ndarray, classes
) -> tuple[np.ndarray, float]:
    """SHAP values of the Class 1 score and the matching base value."""
    classes = list(classes)
    if classes != [0, 1]:
        raise ExplainError(f"unexpected class order {classes}")
    with contextlib.redirect_stderr(io.StringIO()):  # silence shap's progress bar
        values = np.asarray(explainer.shap_values(X, check_additivity=False))
    base = np.atleast_1d(np.asarray(explainer.expected_value, dtype=float))
    if values.ndim == 3:  # (rows, features, classes)
        values = values[..., 1]
        base_value = float(base[1])
    elif values.ndim == 2 and len(base) == 1:
        base_value = float(base[0])
    else:
        raise ExplainError(f"unexpected SHAP output shape {values.shape}")
    if values.shape != X.shape:
        raise ExplainError(
            f"SHAP values {values.shape} do not match the inputs {X.shape}"
        )
    return values, base_value


def check_reconstruction(
    base_value: float, contributions: np.ndarray, scores: np.ndarray, label: str
) -> float:
    """Return the largest error; raise if it exceeds the explicit tolerance."""
    error = float(np.max(np.abs(base_value + contributions.sum(axis=1) - scores)))
    if not error <= RECONSTRUCTION_TOLERANCE:
        raise ExplainError(
            f"{label}: base value plus the sum of contributions differs from the score "
            f"by {error:.3e}, above the tolerance {RECONSTRUCTION_TOLERANCE:.0e}"
        )
    return error


def decision(score: float, threshold: float) -> str:
    return "Class 1 (flagged)" if score >= threshold else "Class 0 (not flagged)"


def choose_local_rows(scores: np.ndarray, threshold: float) -> list[dict]:
    """Rows to explain: lowest, highest and the nearest on each side of the threshold.

    Ties go to the lowest row position. A side without rows is reported, not invented.
    """
    order = np.arange(len(scores))
    below = order[scores < threshold]
    above = order[scores >= threshold]
    picks = [
        ("lowest_score", int(np.argmin(scores))),
        ("highest_score", int(np.argmax(scores))),
    ]
    notes = {}
    if len(below):
        top = scores[below].max()
        picks.append(("nearest_below_threshold", int(below[scores[below] == top][0])))
    else:
        notes["nearest_below_threshold"] = "no row scores below the threshold"
    if len(above):
        low = scores[above].min()
        picks.append(
            ("nearest_at_or_above_threshold", int(above[scores[above] == low][0]))
        )
    else:
        notes["nearest_at_or_above_threshold"] = (
            "no row scores at or above the threshold"
        )
    return [{"role": r, "row_position": p} for r, p in picks] + [
        {"role": r, "row_position": None, "note": n} for r, n in notes.items()
    ]


def _digest(values: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype=np.int64).tobytes()
    ).hexdigest()


# -------------------------------------------------------------------- plots


def plot_global(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True)
    order = table.sort_values("mean_abs_shap_sample", ascending=False).head(15)
    names = order["feature"].tolist()[::-1]
    for ax, column, title in (
        (axes[0], "mean_abs_shap_sample", "Random sample of development rows"),
        (axes[1], "mean_abs_shap_class_1", "Class 1 rows of development"),
    ):
        ax.barh(
            names,
            order.set_index("feature").loc[names, column],
            color="#4c78a8",
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("mean |SHAP| (change in the Class 1 score)")
    fig.suptitle(
        "Global importance of the saved Random Forest (top 15; V1..V28 are anonymised "
        "PCA components)",
        fontsize=10,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_local(cases: list[dict], names: list[str], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    flat = axes.ravel()
    for ax in flat:
        ax.axis("off")
    for ax, case in zip(flat, cases, strict=False):
        ax.axis("on")
        contribution = np.array([case["contributions"][n] for n in names])
        order = np.argsort(-np.abs(contribution))[:TOP_FEATURES_PLOTTED][::-1]
        shown = contribution[order]
        other = float(contribution.sum() - shown.sum())
        labels = [names[i] for i in order] + [
            f"other {len(names) - len(order)} features"
        ]
        values = np.append(shown, other)
        ax.barh(
            labels,
            values,
            color=["#e45756" if v > 0 else "#4c78a8" for v in values],
        )
        ax.axvline(0, color="black", linewidth=0.6)
        ax.set_title(
            f"{case['role'].replace('_', ' ')}: row {case['row_position']}\n"
            f"score {case['score']:.4f}, threshold {case['threshold']:.4f} -> "
            f"{case['decision']}; label {case['label']}",
            fontsize=8.5,
        )
        ax.set_xlabel(
            f"contribution to the score (base value {case['base_value']:.4f})"
        )
    fig.suptitle(
        "Local SHAP explanations (red raises the score, blue lowers it)", fontsize=10
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main flow


def _json(path: Path, doc: dict) -> None:
    path.write_text(
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def report_markdown(report: dict) -> str:
    lines = [
        "# SHAP explanation of the saved Random Forest (development only)",
        "",
        (
            "Attributions of the model's Class 1 score, not causes of fraud. Scores are not "
            "calibrated probabilities. The test set was not opened and nothing was retrained."
        ),
        "",
        f"- Pipeline SHA-256: `{report['pipeline_sha256']}`",
        f"- Development SHA-256: `{report['development_sha256']}`",
        f"- Threshold (fixed in Stage 8): {report['threshold']:.10f}",
        (
            f"- SHAP {report['shap_version']}, interventional, seed {report['seed']}, background "
            f"{report['background']['rows']} development rows (mean score "
            f"{report['background']['mean_score']:.6f} = base value)"
        ),
        (
            f"- Reconstruction: largest |base + sum(contributions) - score| = "
            f"{report['reconstruction']['max_error']:.2e} (tolerance "
            f"{report['reconstruction']['tolerance']:.0e}) over "
            f"{report['reconstruction']['rows_checked']} rows"
        ),
        "",
        "## Global importance (mean |SHAP|)",
        "",
        (
            f"Sample: {report['global']['sample_rows']} random development rows; "
            f"Class 1 sample: {report['global']['class_1_rows']} rows."
        ),
        "",
        "| Rank | Feature | Mean abs SHAP (sample) | Mean abs SHAP (Class 1) | Note |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(report["global"]["top_features"], start=1):
        lines.append(
            f"| {i} | {r['feature']} | {r['mean_abs_shap_sample']:.6f} | "
            f"{r['mean_abs_shap_class_1']:.6f} | {r['note']} |"
        )
    lines += ["", "## Local cases", ""]
    for c in report["local"]:
        if c.get("row_position") is None:
            lines.append(f"- {c['role']}: not available ({c['note']})")
            continue
        top = sorted(c["contributions"].items(), key=lambda kv: -abs(kv[1]))[:3]
        lines.append(
            f"- {c['role']}: row {c['row_position']}, score {c['score']:.6f}, "
            f"threshold {c['threshold']:.6f}, {c['decision']}, label {c['label']}; "
            "largest contributions " + ", ".join(f"{k} {v:+.4f}" for k, v in top)
        )
    lines += ["", "## Caveats", ""] + [f"- {x}" for x in report["caveats"]] + [""]
    return "\n".join(lines)


def explain(
    input_path: Path,
    metadata_path: Path,
    model_dir: Path,
    output_dir: Path,
    seed: int = SEED,
    background_size: int = BACKGROUND_SIZE,
    sample_size: int = SAMPLE_SIZE,
    fraud_sample_size: int = FRAUD_SAMPLE_SIZE,
) -> dict:
    validate_options(seed, background_size, sample_size, fraud_sample_size)
    protected = {
        f"fixed {name}": model_dir / name
        for name in (*PREPARE_OUTPUTS, *EVALUATE_OUTPUTS)
    }
    check_outputs_do_not_overwrite_inputs(
        input_path,
        metadata_path,
        output_dir,
        names=OUTPUT_NAMES,
        extra_protected=protected,
    )
    # Hashes of the pipeline, threshold report and reservation, before anything is loaded.
    manifest = verify_fixed_pipeline(model_dir, metadata_path)
    if manifest.get("family") != "random_forest":
        raise ExplainError(
            f"the saved pipeline is {manifest.get('selected_candidate')!r} "
            f"({manifest.get('family')}); this command explains the Random Forest"
        )
    dev_path = resolve_registered_development(
        input_path, metadata_path, purpose="explanation", error_cls=RegisteredInputError
    )
    if sha256_file(dev_path) != manifest["development"]["sha256"]:
        raise ExplainError(
            "the development partition does not match the saved pipeline"
        )
    validate_csv(dev_path)
    df = pd.read_csv(dev_path)
    if len(df) != manifest["development"]["rows"]:
        raise ExplainError("the development row count differs from the manifest")
    X_raw, y = split_features_target(df)
    labels = y.to_numpy()

    pipeline = joblib.load(model_dir / manifest["files"]["pipeline"]["file"])
    threshold = manifest["threshold"]["value"]
    preprocessor, model = pipeline[:-1], pipeline.named_steps["model"]
    names = feature_names(preprocessor)
    X = np.asarray(preprocessor.transform(X_raw), dtype=float)
    if X.shape[1] != len(names) or X.shape[1] != model.n_features_in_:
        raise ExplainError("the transformed inputs do not match the model's features")
    scores = model.predict_proba(X)[:, list(model.classes_).index(1)]

    rng = np.random.default_rng(seed)
    background_idx = np.sort(
        rng.choice(len(df), size=min(background_size, len(df)), replace=False)
    )
    sample_idx = np.sort(
        rng.choice(len(df), size=min(sample_size, len(df)), replace=False)
    )
    class_1 = np.flatnonzero(labels == 1)
    fraud_idx = np.sort(
        rng.choice(class_1, size=min(fraud_sample_size, len(class_1)), replace=False)
    )
    local = choose_local_rows(scores, threshold)
    local_idx = np.array(
        [c["row_position"] for c in local if c["row_position"] is not None], dtype=int
    )

    # shap keeps only 100 rows of a plain array by default: pass a masker that keeps
    # every selected reference row, and check what the explainer really uses.
    reference = X[background_idx]
    explainer = shap.TreeExplainer(
        model,
        data=shap.maskers.Independent(reference, max_samples=len(reference)),
        feature_perturbation="interventional",
        model_output="raw",
    )
    if explainer.data.shape[0] != len(background_idx):
        raise ExplainError(
            f"the explainer uses {explainer.data.shape[0]} reference rows instead of the "
            f"{len(background_idx)} selected"
        )
    errors, checked = [], 0
    results = {}
    for key, idx in (
        ("sample", sample_idx),
        ("class_1", fraud_idx),
        ("local", local_idx),
    ):
        if len(idx) == 0:
            results[key] = (np.empty((0, len(names))), None)
            continue
        values, base_value = class_1_contributions(explainer, X[idx], model.classes_)
        # end-to-end: the full saved pipeline on the raw rows gives the same score
        pipe_scores = pipeline.predict_proba(X_raw.iloc[idx])[:, 1]
        if float(np.max(np.abs(pipe_scores - scores[idx]))) > 1e-12:
            raise ExplainError(
                "transformed-input scores differ from the pipeline scores"
            )
        errors.append(check_reconstruction(base_value, values, scores[idx], key))
        checked += len(idx)
        results[key] = (values, base_value)

    base_value = results["sample"][1]
    background_mean = float(scores[background_idx].mean())
    if abs(base_value - background_mean) > RECONSTRUCTION_TOLERANCE:
        raise ExplainError(
            "the base value is not the mean score of the background sample"
        )

    table = pd.DataFrame(
        {
            "feature": names,
            "mean_abs_shap_sample": np.abs(results["sample"][0]).mean(axis=0),
            "mean_abs_shap_class_1": np.abs(results["class_1"][0]).mean(axis=0)
            if len(fraud_idx)
            else np.nan,
            "note": [FEATURE_NOTES[n] for n in names],
        }
    )
    table = table.sort_values(
        ["mean_abs_shap_sample", "feature"], ascending=[False, True]
    )
    table.insert(0, "rank", range(1, len(table) + 1))

    local_values = results["local"][0]
    cases, position = [], 0
    for item in local:
        if item["row_position"] is None:
            cases.append(item)
            continue
        i = item["row_position"]
        contribution = local_values[position]
        position += 1
        cases.append(
            {
                "role": item["role"],
                "row_position": i,
                "label": int(labels[i]),
                "score": float(scores[i]),
                "threshold": threshold,
                "decision": decision(float(scores[i]), threshold),
                "base_value": float(results["local"][1]),
                "contributions": {
                    n: float(v) for n, v in zip(names, contribution, strict=True)
                },
                "reconstructed_score": float(results["local"][1] + contribution.sum()),
                "features": {n: float(X_raw.iloc[i][n]) for n in names},
            }
        )

    def rounded(case):
        out = dict(case)
        for k in ("score", "base_value", "reconstructed_score"):
            if k in out:
                out[k] = _r(out[k])
        if "contributions" in out:
            out["contributions"] = {k: _r(v) for k, v in out["contributions"].items()}
        return out

    shown = [rounded(c) for c in cases]
    top = table.head(15)
    report = {
        "schema_version": 1,
        "scope": "registered development partition only; the test set was not opened and "
        "nothing was retrained",
        "selected_candidate": manifest["selected_candidate"],
        "pipeline_sha256": manifest["files"]["pipeline"]["sha256"],
        "development_sha256": manifest["development"]["sha256"],
        "threshold": threshold,
        "reference_threshold": THRESHOLD,
        "shap_version": shap.__version__,
        "method": "shap.TreeExplainer, interventional, model_output raw (Class 1 score)",
        "seed": seed,
        "feature_names": names,
        "feature_notes": FEATURE_NOTES,
        "background": {
            "rows": len(background_idx),
            "rows_used_by_explainer": int(explainer.data.shape[0]),
            "source": "random sample of development rows (positions in development.csv)",
            "row_positions_sha256": _digest(background_idx),
            "row_positions": background_idx.tolist(),
            "mean_score": _r(background_mean),
        },
        "reconstruction": {
            "tolerance": RECONSTRUCTION_TOLERANCE,
            "max_error": float(max(errors)),
            "rows_checked": checked,
            "base_value": _r(base_value),
        },
        "global": {
            "sample_rows": len(sample_idx),
            "sample_row_positions_sha256": _digest(sample_idx),
            "class_1_rows": len(fraud_idx),
            "class_1_row_positions_sha256": _digest(fraud_idx),
            "top_features": [
                {
                    "feature": r.feature,
                    "mean_abs_shap_sample": _r(r.mean_abs_shap_sample),
                    "mean_abs_shap_class_1": _r(r.mean_abs_shap_class_1),
                    "note": r.note,
                }
                for r in top.itertuples()
            ],
        },
        "local": shown,
        "scores_are_in_sample": True,
        "caveats": build_caveats(seed, len(background_idx)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    rounded_table = table.copy()
    for column in ("mean_abs_shap_sample", "mean_abs_shap_class_1"):
        rounded_table[column] = rounded_table[column].map(_r)
    rounded_table.to_csv(output_dir / GLOBAL_CSV, index=False, lineterminator="\n")
    _json(output_dir / LOCAL_JSON, {"threshold": threshold, "cases": shown})
    _json(output_dir / REPORT_JSON, report)
    (output_dir / REPORT_MD).write_text(report_markdown(report), encoding="utf-8")
    plot_global(table, output_dir / GLOBAL_PLOT)
    plot_local(
        [c for c in cases if c.get("row_position") is not None],
        names,
        output_dir / LOCAL_PLOT,
    )
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.explain",
        description="SHAP explanations of the Random Forest saved in Stage 8 (development only).",
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="the registered development partition"
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--background-size", type=int, default=BACKGROUND_SIZE)
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = explain(
            args.input,
            args.metadata,
            args.model_dir,
            args.output_dir,
            seed=args.seed,
            background_size=args.background_size,
            sample_size=args.sample_size,
        )
    except (
        RegisteredInputError,
        ValidationError,
        ProtocolError,
        EvaluationError,
        ExplainError,
    ) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc}: {exc.filename}", file=sys.stderr)
        return EXIT_UNREADABLE
    top = ", ".join(r["feature"] for r in report["global"]["top_features"][:5])
    print(f"Top features by mean |SHAP|: {top}")
    print(
        f"Reconstruction max error {report['reconstruction']['max_error']:.2e} "
        f"(tolerance {RECONSTRUCTION_TOLERANCE:.0e}) over "
        f"{report['reconstruction']['rows_checked']} rows"
    )
    for c in report["local"]:
        if c.get("row_position") is None:
            print(f"{c['role']}: not available ({c['note']})")
        else:
            print(
                f"{c['role']}: row {c['row_position']} score {c['score']:.4f} {c['decision']}"
            )
    print(f"Reports: {args.output_dir}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
