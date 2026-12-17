"""Descriptive EDA on the registered development partition only.

The entry point accepts only the development partition recorded in the
reservation metadata (see ``fraudlens.reserve``). The full CSV, the reserved
test set and any other file are rejected. V1..V28 are anonymized PCA
components; every association reported here is descriptive, not causal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend; must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraudlens.ingestion import ValidationError, validate_csv
from fraudlens.reserve import (
    DEFAULT_OUTPUT_DIR,
    METADATA_FILE,
    RegisteredInputError,
    resolve_registered_development,
)

DEFAULT_METADATA = DEFAULT_OUTPUT_DIR / METADATA_FILE
DEFAULT_EDA_DIR = Path("artifacts/eda")
V_COLUMNS = [f"V{i}" for i in range(1, 29)]

EXIT_OK = 0
EXIT_REJECTED = 1
EXIT_UNREADABLE = 2


class EdaInputError(RegisteredInputError):
    """The input is not the registered development partition."""


def resolve_development(input_path: Path, metadata_path: Path) -> Path:
    """Return the input path if it is the registered development partition."""
    return resolve_registered_development(
        input_path, metadata_path, purpose="EDA", error_cls=EdaInputError
    )


def _finite_max(values) -> float | None:
    """Largest finite value, or None when no value is defined."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.max()) if arr.size else None


def _strict(obj, path: str = "", missing: list[str] | None = None):
    """Replace NaN/inf by None (JSON null) and list the affected field paths."""
    if missing is None:
        missing = []
    if isinstance(obj, dict):
        clean = {
            k: _strict(v, f"{path}.{k}" if path else str(k), missing)[0]
            for k, v in obj.items()
        }
        return clean, missing
    if isinstance(obj, list):
        return [
            _strict(v, f"{path}[{i}]", missing)[0] for i, v in enumerate(obj)
        ], missing
    if isinstance(obj, float) and not np.isfinite(obj):
        missing.append(path)
        return None, missing
    if obj is None:
        missing.append(path)
    return obj, missing


def _pct(x: float) -> float:
    return float(round(100 * x, 6))


def _quality(df: pd.DataFrame) -> dict:
    return {
        "missing_cells": int(df.isna().sum().sum()),
        "non_numeric_columns": [
            c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
        ],
        "negative_amount_rows": int((df["Amount"] < 0).sum()),
        "zero_amount_rows": int((df["Amount"] == 0).sum()),
        "time_non_decreasing_in_file": bool(df["Time"].is_monotonic_increasing),
        "class_values": sorted(int(v) for v in df["Class"].unique()),
    }


def _duplicates(df: pd.DataFrame) -> dict:
    features = [c for c in df.columns if c != "Class"]
    exact_extra = int(df.duplicated(keep="first").sum())
    exact_in_groups = int(df.duplicated(keep=False).sum())
    feat_extra = int(df.duplicated(subset=features, keep="first").sum())
    # Groups with identical features but different labels (label conflicts).
    labels = df.groupby(features, sort=False)["Class"].nunique()
    conflicts = int((labels > 1).sum())
    extra_by_class = (
        df[df.duplicated(keep="first")]["Class"].value_counts().sort_index()
    )
    return {
        "exact_duplicate_extra_rows": exact_extra,
        "exact_duplicate_rows_in_groups": exact_in_groups,
        "exact_duplicate_extra_rows_by_class": {
            str(int(k)): int(v) for k, v in extra_by_class.items()
        },
        "feature_duplicate_extra_rows_ignoring_class": feat_extra,
        "feature_groups_with_conflicting_class": conflicts,
        "note": "Exact duplicates are reported only; none are removed here.",
    }


def _class_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["Class"].value_counts().sort_index()
    return pd.DataFrame(
        {
            "Class": counts.index,
            "rows": counts.values,
            "percent": (100 * counts / counts.sum()).round(6).values,
        }
    )


def _describe(series: pd.Series) -> dict:
    q = series.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "p01": float(q[0.01]),
        "p25": float(q[0.25]),
        "median": float(q[0.5]),
        "p75": float(q[0.75]),
        "p99": float(q[0.99]),
        "max": float(series.max()),
        "skew": float(series.skew()),
    }


def _by_class(df: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = {"all": _describe(df[column])}
    for cls, part in df.groupby("Class"):
        rows[f"Class={int(cls)}"] = _describe(part[column])
    out = pd.DataFrame(rows).T
    out.index.name = "group"
    return out.reset_index()


def _v_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    desc = df[V_COLUMNS].describe().T
    desc["skew"] = df[V_COLUMNS].skew()
    desc["kurtosis"] = df[V_COLUMNS].kurt()
    desc.index.name = "feature"

    means = df.groupby("Class")[V_COLUMNS].mean().T
    diff = pd.DataFrame(index=means.index)
    for cls in means.columns:
        diff[f"mean_class_{int(cls)}"] = means[cls]
    if {0, 1} <= set(means.columns):
        std = df[V_COLUMNS].std()
        # Undefined (NaN) where the feature is constant or has a single row.
        diff["std_mean_diff_1_minus_0"] = (means[1] - means[0]) / std.where(std > 0)
    diff.index.name = "feature"

    corr = df[V_COLUMNS].corr().to_numpy()
    off = corr[~np.eye(len(V_COLUMNS), dtype=bool)]
    corr_info = {
        "max_abs_correlation_between_v_features": _finite_max(np.abs(off)),
        "max_abs_correlation_with_amount": _finite_max(
            df[V_COLUMNS].corrwith(df["Amount"]).abs()
        ),
        "max_abs_correlation_with_time": _finite_max(
            df[V_COLUMNS].corrwith(df["Time"]).abs()
        ),
    }
    return desc.reset_index(), diff.reset_index(), corr_info


# --------------------------------------------------------------------- plots


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_class(class_table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = [f"Class {int(c)}" for c in class_table["Class"]]
    bars = ax.bar(
        labels, class_table["rows"], color=["#4c78a8", "#e45756"][: len(labels)]
    )
    ax.set_yscale("log")
    ax.set_ylabel("Rows (log scale)")
    ax.set_title("Class distribution (development set)")
    for bar, n, pct in zip(bars, class_table["rows"], class_table["percent"]):
        ax.annotate(
            f"{n:,} ({pct:.3f}%)",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    _save(fig, path)


def _note(ax, text: str) -> None:
    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=10,
        color="#555555",
        wrap=True,
    )


def _plot_amount(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    positive = df[df["Amount"] > 0]
    if positive.empty:
        bins = None
    else:
        low, high = float(positive["Amount"].min()), float(positive["Amount"].max())
        if low == high:  # a single distinct positive value: give the bin a width
            bins = np.array([low / 1.1, low * 1.1])
        else:
            bins = np.logspace(np.log10(low), np.log10(high), 50)
    for cls, color in ((0, "#4c78a8"), (1, "#e45756")):
        if bins is None:
            break
        part = positive[positive["Class"] == cls]["Amount"]
        if len(part):
            axes[0].hist(
                part,
                bins=bins,
                weights=np.full(len(part), 1 / len(part)),
                histtype="step",
                color=color,
                linewidth=1.6,
                label=f"Class {cls} (n={len(part):,})",
            )
    axes[0].set_xlabel("Amount (log scale, Amount > 0)")
    axes[0].set_ylabel("Share of class rows per bin")
    axes[0].set_title("Amount distribution by class")
    if bins is None:
        _note(axes[0], "Not available: no positive Amount values")
    else:
        axes[0].set_xscale("log")
        axes[0].legend()
    groups = [df[df["Class"] == c]["Amount"] for c in sorted(df["Class"].unique())]
    axes[1].boxplot(
        groups, tick_labels=[f"Class {int(c)}" for c in sorted(df["Class"].unique())]
    )
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("Amount (symlog scale)")
    axes[1].set_title("Amount by class")
    _save(fig, path)


def _plot_time(df: pd.DataFrame, path: Path) -> None:
    hours = np.floor(df["Time"] / 3600).astype(int)
    table = pd.crosstab(hours, df["Class"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cls, color in ((0, "#4c78a8"), (1, "#e45756")):
        if cls in table.columns:
            axes[0].plot(
                table.index,
                table[cls].where(table[cls] > 0),
                marker="o",
                ms=3,
                color=color,
                label=f"Class {cls}",
            )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Hours since first transaction")
    axes[0].set_ylabel("Rows per hour (log scale)")
    axes[0].set_title("Transactions per hour by class")
    axes[0].legend()
    if 1 in table.columns:
        rate = 100 * table[1] / table.sum(axis=1)
        axes[1].bar(table.index, rate, color="#e45756")
    else:
        _note(axes[1], "Not available: no Class 1 rows")
    axes[1].set_xlabel("Hours since first transaction")
    axes[1].set_ylabel("Class 1 share of the hour (%)")
    axes[1].set_title("Share of Class 1 per hour (descriptive)")
    _save(fig, path)


def _plot_v_boxplots(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.boxplot([df[c] for c in V_COLUMNS], tick_labels=V_COLUMNS, showfliers=False)
    ax.set_ylabel("Value (outliers hidden)")
    ax.set_title("V1-V28 distributions (anonymized PCA components)")
    ax.tick_params(axis="x", rotation=90, labelsize=8)
    _save(fig, path)


def _plot_v_class_diff(diff: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    if "std_mean_diff_1_minus_0" in diff:
        ordered = diff.reindex(
            diff["std_mean_diff_1_minus_0"].abs().sort_values().index
        )
        ax.barh(ordered["feature"], ordered["std_mean_diff_1_minus_0"], color="#72b7b2")
    else:
        _note(ax, "Not available: requires both classes in development")
    if (
        "std_mean_diff_1_minus_0" in diff
        and diff["std_mean_diff_1_minus_0"].isna().all()
    ):
        _note(ax, "Not available: V features are constant or undefined")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("(mean Class 1 - mean Class 0) / overall std")
    ax.set_title("Descriptive class mean differences, V1-V28 (not causal)")
    _save(fig, path)


# ----------------------------------------------------------------------- run


def run_eda(dev_path: Path, output_dir: Path) -> dict:
    """Generate tables, summary and plots from the development CSV."""
    df = pd.read_csv(dev_path)
    tables_dir, plots_dir = output_dir / "tables", output_dir / "plots"
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    class_table = _class_table(df)
    amount_table = _by_class(df, "Amount")
    time_table = _by_class(df, "Time")
    v_desc, v_diff, corr_info = _v_tables(df)

    class_table.to_csv(tables_dir / "class_distribution.csv", index=False)
    amount_table.to_csv(tables_dir / "amount_summary.csv", index=False)
    time_table.to_csv(tables_dir / "time_summary.csv", index=False)
    v_desc.to_csv(tables_dir / "v_features_summary.csv", index=False)
    v_diff.to_csv(tables_dir / "v_class_mean_differences.csv", index=False)

    _plot_class(class_table, plots_dir / "class_distribution.png")
    _plot_amount(df, plots_dir / "amount_distribution.png")
    _plot_time(df, plots_dir / "time_distribution.png")
    _plot_v_boxplots(df, plots_dir / "v_features_boxplots.png")
    _plot_v_class_diff(v_diff, plots_dir / "v_class_mean_differences.png")

    counts = df["Class"].value_counts()
    has_two_classes = len(counts) >= 2
    diffs = (
        v_diff["std_mean_diff_1_minus_0"].dropna()
        if "std_mean_diff_1_minus_0" in v_diff
        else pd.Series(dtype=float)
    )
    largest = (
        {
            "feature": str(v_diff.loc[diffs.abs().idxmax(), "feature"]),
            "std_mean_diff_1_minus_0": float(diffs.loc[diffs.abs().idxmax()]),
        }
        if not diffs.empty
        else None
    )
    notes = []
    if not has_two_classes:
        notes.append(
            "Development has a single class: majority_to_minority_ratio and class "
            "mean differences are not available."
        )
    if not (df["Amount"] > 0).any():
        notes.append("No positive Amount values: the positive-Amount panel is empty.")
    if largest is None and has_two_classes:
        notes.append(
            "Standardized class mean differences are not available "
            "(V features constant or too few rows)."
        )
    summary = {
        "scope": "development partition only",
        "shape": {"rows": len(df), "columns": int(df.shape[1])},
        "time_range_seconds": [float(df["Time"].min()), float(df["Time"].max())],
        "class_counts": {str(int(k)): int(v) for k, v in counts.sort_index().items()},
        "class_1_percent": _pct((df["Class"] == 1).mean()),
        "majority_to_minority_ratio": (
            float(counts.max() / counts.min()) if has_two_classes else None
        ),
        "quality": _quality(df),
        "duplicates": _duplicates(df),
        "amount": {
            r["group"]: {k: v for k, v in r.items() if k != "group"}
            for r in amount_table.to_dict("records")
        },
        "time": {
            r["group"]: {k: v for k, v in r.items() if k != "group"}
            for r in time_table.to_dict("records")
        },
        "v_features": corr_info
        | {
            "largest_abs_std_mean_difference": largest,
            "note": "V1-V28 are anonymized PCA components; associations are descriptive.",
        },
    }
    summary, missing = _strict(summary)
    summary["notes"] = notes
    summary["unavailable_fields"] = sorted(missing)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(_summary_markdown(summary), encoding="utf-8")
    return summary


def _fmt(value, spec: str = "g") -> str:
    return "not available" if value is None else format(value, spec)


def _summary_markdown(s: dict) -> str:
    dup, qual = s["duplicates"], s["quality"]
    lines = [
        "# EDA summary (development partition only)",
        "",
        f"- Shape: {s['shape']['rows']:,} rows x {s['shape']['columns']} columns",
        (
            f"- Time range: {_fmt(s['time_range_seconds'][0])} to "
            f"{_fmt(s['time_range_seconds'][1])} s"
        ),
        f"- Class counts: {s['class_counts']} (Class 1 = {_fmt(s['class_1_percent'], '.4f')}%)",
        f"- Majority-to-minority ratio: {_fmt(s['majority_to_minority_ratio'])}",
        (
            f"- Missing cells: {qual['missing_cells']}; negative Amount rows: "
            f"{qual['negative_amount_rows']}; zero Amount rows: {qual['zero_amount_rows']}"
        ),
        (
            f"- Exact duplicate extra rows: {dup['exact_duplicate_extra_rows']} "
            f"(by class: {dup['exact_duplicate_extra_rows_by_class']})"
        ),
        f"- Feature groups with conflicting Class: {dup['feature_groups_with_conflicting_class']}",
        (
            f"- Max |corr| between V features: "
            f"{_fmt(s['v_features']['max_abs_correlation_between_v_features'], '.4f')}"
        ),
        *[f"- NOTE: {n}" for n in s["notes"]],
        "",
        "V1-V28 are anonymized PCA components. Associations are descriptive only.",
        "",
    ]
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.eda",
        description="Descriptive EDA on the registered development partition.",
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="the registered development partition"
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EDA_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        dev = resolve_development(args.input, args.metadata)
        validate_csv(dev)
        summary = run_eda(dev, args.output_dir)
    except (EdaInputError, ValidationError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return EXIT_REJECTED
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc}: {exc.filename}", file=sys.stderr)
        return EXIT_UNREADABLE
    shape = summary["shape"]
    print(
        f"OK: EDA on development partition ({shape['rows']} rows, "
        f"{shape['columns']} columns); outputs in {args.output_dir}"
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
