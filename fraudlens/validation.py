"""Temporal validation protocol inside the development partition.

Three expanding-window folds: the oldest ~40% of development rows (by ``Time``)
is the first training window, and three consecutive blocks of ~20% each are the
validation windows. Fold ``k`` trains on every block before block ``k`` and
validates on block ``k``.

Boundaries are chosen from ``Time`` only. Rows sharing a ``Time`` always stay in
the same block: a boundary is the ``Time`` of the row at the target position in
Time order, and every row with ``Time >= boundary`` belongs to the later block.
Block sizes can therefore deviate slightly from the targets when Time ties
straddle a target position. ``Class`` is read only afterwards, to report whether
each window can evaluate both classes; the strategy is never changed silently.

The reserved test set is never read here: only its SHA-256 is compared with the
manifest.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraudlens.ingestion import ValidationError, validate_csv
from fraudlens.reserve import (
    DEFAULT_OUTPUT_DIR,
    METADATA_FILE,
    RegisteredInputError,
    resolve_registered_development,
    same_path,
    sha256_file,
)

DEFAULT_METADATA = DEFAULT_OUTPUT_DIR / METADATA_FILE
DEFAULT_REPORT_DIR = Path("artifacts/validation")
REPORT_JSON = "temporal_cv_report.json"
REPORT_MD = "temporal_cv_report.md"
N_FOLDS = 3
INITIAL_TRAIN_FRACTION = 0.4

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREADABLE = 2
EXIT_CLASS_COVERAGE = 3

_FEATURES = ["Time", "Amount", *(f"V{i}" for i in range(1, 29))]  # Class excluded
_FEATURES_NO_TIME = _FEATURES[1:]


class FoldError(Exception):
    """Folds cannot be formed from the data (for example, too many Time ties)."""


class ProtocolError(Exception):
    """A fold violates the temporal protocol (separation, disjointness)."""


@dataclass(frozen=True)
class Fold:
    """Positional row indices of one fold (indices refer to the input order)."""

    number: int
    train_idx: np.ndarray
    val_idx: np.ndarray


def block_starts(
    times,
    n_folds: int = N_FOLDS,
    initial_train_fraction: float = INITIAL_TRAIN_FRACTION,
) -> list[float]:
    """Return the ``n_folds`` Time values at which blocks 1..n_folds begin.

    The target position of block ``j`` is ``round(n * (f + (1 - f) * (j - 1) /
    n_folds))`` with ``f`` the initial training fraction; the boundary is the
    Time found at that position in Time order. Raises ``FoldError`` when a block
    would be empty.
    """
    if n_folds < 1 or not 0 < initial_train_fraction < 1:
        raise ValueError("need n_folds >= 1 and 0 < initial_train_fraction < 1")
    ordered = np.sort(np.asarray(times, dtype=float))
    n = len(ordered)
    starts: list[float] = []
    for j in range(n_folds):
        edge = initial_train_fraction + (1 - initial_train_fraction) * j / n_folds
        position = int(np.floor(edge * n + 0.5))
        if position <= 0 or position >= n:
            raise FoldError(f"{n} rows are too few for {n_folds} expanding folds")
        starts.append(float(ordered[position]))
    if starts[0] <= ordered[0] or any(b <= a for a, b in itertools.pairwise(starts)):
        raise FoldError(
            "Time ties make at least one block empty; boundaries "
            f"{starts} are not strictly increasing"
        )
    return starts


def temporal_folds(
    times,
    n_folds: int = N_FOLDS,
    initial_train_fraction: float = INITIAL_TRAIN_FRACTION,
) -> list[Fold]:
    """Expanding-window folds as row indices; independent of row order and Class."""
    t = np.asarray(times, dtype=float)
    starts = block_starts(t, n_folds, initial_train_fraction)
    block = np.searchsorted(np.asarray(starts), t, side="right")  # 0..n_folds
    return [
        Fold(
            number=k,
            train_idx=np.flatnonzero(block < k),
            val_idx=np.flatnonzero(block == k),
        )
        for k in range(1, n_folds + 1)
    ]


def verify_folds(
    times,
    folds: list[Fold],
    n_folds: int = N_FOLDS,
    initial_train_fraction: float = INITIAL_TRAIN_FRACTION,
) -> dict[str, bool]:
    """Check the full expanding-window protocol on the data; raise on any violation.

    Besides the structural checks, the index sets must be exactly the blocks the
    protocol prescribes for ``times``, so a fold with a missing or extra row is
    rejected, and so is an empty list or a wrong number of folds.
    """
    t = np.asarray(times, dtype=float)
    n = len(t)
    if len(folds) != n_folds:
        raise ProtocolError(f"expected {n_folds} folds, found {len(folds)}")
    if [f.number for f in folds] != list(range(1, n_folds + 1)):
        raise ProtocolError("folds must be numbered 1..n in order")

    sets: list[tuple[set[int], set[int]]] = []
    for fold in folds:
        train, val = fold.train_idx, fold.val_idx
        if len(train) == 0 or len(val) == 0:
            raise ProtocolError(f"fold {fold.number} has an empty side")
        for side, idx in (("training", train), ("validation", val)):
            if len(np.unique(idx)) != len(idx):
                raise ProtocolError(f"fold {fold.number}: repeated {side} indices")
            if idx.min() < 0 or idx.max() >= n:
                raise ProtocolError(f"fold {fold.number}: {side} index out of range")
        train_set, val_set = set(train.tolist()), set(val.tolist())
        if train_set & val_set:
            raise ProtocolError(f"fold {fold.number}: a row is on both sides")
        if not t[train].max() < t[val].min():
            raise ProtocolError(
                f"fold {fold.number}: max train Time is not below min validation Time"
            )
        if set(t[train].tolist()) & set(t[val].tolist()):
            raise ProtocolError(
                f"fold {fold.number}: a Time value crosses the boundary"
            )
        # Rows sharing a Time stay together: nothing else may carry a Time that
        # appears on this side.
        for side, idx, members in (
            ("training", train, train_set),
            ("validation", val, val_set),
        ):
            if set(np.flatnonzero(np.isin(t, t[idx])).tolist()) != members:
                raise ProtocolError(
                    f"fold {fold.number}: rows with the same Time are split "
                    f"away from the {side} window"
                )
        sets.append((train_set, val_set))

    for k in range(1, n_folds):
        previous_train, previous_val = sets[k - 1]
        if sets[k][0] != previous_train | previous_val:
            raise ProtocolError(
                f"fold {k + 1} training window must be exactly the training and "
                f"validation rows of fold {k}"
            )
        previous_idx = folds[k - 1].val_idx
        if sets[k - 1][1] & sets[k][1]:
            raise ProtocolError("validation blocks overlap")
        if not t[previous_idx].max() < t[folds[k].val_idx].min():
            raise ProtocolError("validation blocks are not consecutive in Time")

    expected = temporal_folds(t, n_folds, initial_train_fraction)
    for fold, wanted in zip(folds, expected):
        if sets[fold.number - 1] != (
            set(wanted.train_idx.tolist()),
            set(wanted.val_idx.tolist()),
        ):
            raise ProtocolError(
                f"fold {fold.number} does not match the protocol blocks"
            )
    return {
        "fold_count_and_numbering": True,
        "train_before_validation": True,
        "train_validation_rows_disjoint": True,
        "time_values_do_not_cross_boundary": True,
        "same_time_rows_kept_together": True,
        "training_windows_expanding_exactly": True,
        "validation_blocks_disjoint_and_consecutive": True,
        "folds_match_protocol_blocks": True,
    }


# ------------------------------------------------------------- development


def verify_manifest(metadata_path: Path) -> dict:
    """Compare partition hashes with the manifest. The test file is only hashed."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    base = metadata_path.parent
    result = {}
    for part in ("development", "test"):
        path = base / metadata[part]["file"]
        if not path.is_file():
            raise ProtocolError(f"{part} partition listed in the manifest is missing")
        if sha256_file(path) != metadata[part]["sha256"]:
            raise ProtocolError(
                f"{part} partition does not match the SHA-256 in the manifest"
            )
        result[part] = {
            "sha256": metadata[part]["sha256"],
            "rows": metadata[part]["rows"],
            "matches_manifest": True,
        }
    result["cutoff_time"] = metadata["cutoff_time"]
    return result


def development_folds(
    input_path: str | Path, metadata_path: str | Path = DEFAULT_METADATA
) -> tuple[pd.DataFrame, list[Fold]]:
    """Load the registered development partition and return it with its folds.

    Rejects the full CSV, the test set, any other file and a modified
    development partition (``RegisteredInputError``).
    """
    dev = resolve_registered_development(
        Path(input_path), Path(metadata_path), purpose="temporal validation"
    )
    validate_csv(dev)
    df = pd.read_csv(dev)
    folds = temporal_folds(df["Time"].to_numpy())
    verify_folds(df["Time"].to_numpy(), folds)
    return df, folds


# ------------------------------------------------------------------ report


def _class_counts(labels: pd.Series) -> dict[str, int]:
    counts = labels.value_counts()
    return {str(c): int(counts.get(c, 0)) for c in (0, 1)}


def _overlap(df: pd.DataFrame, fold: Fold, columns: list[str]) -> dict[str, int]:
    """Validation rows whose identity key (Class excluded) occurs in training."""
    ids = df.groupby(columns, sort=False).ngroup().to_numpy()
    train_ids = set(ids[fold.train_idx].tolist())
    matching = [i for i in ids[fold.val_idx].tolist() if i in train_ids]
    return {
        "validation_rows_with_match_in_training": len(matching),
        "distinct_matching_records": len(set(matching)),
    }


def training_match_mask(df: pd.DataFrame, fold: Fold) -> np.ndarray:
    """Boolean mask over the fold's validation rows: True where the record
    (Amount and V1..V28; ``Time`` and ``Class`` excluded) also occurs in the
    fold's original training rows. Used by the D-006 sensitivity analysis."""
    ids = df.groupby(_FEATURES_NO_TIME, sort=False).ngroup().to_numpy()
    return np.isin(ids[fold.val_idx], np.unique(ids[fold.train_idx]))


def build_report(df: pd.DataFrame, folds: list[Fold], manifest: dict) -> dict:
    times = df["Time"].to_numpy()
    checks = verify_folds(times, folds)
    starts = block_starts(times)
    n = len(df)
    fold_reports, problems = [], []
    for fold in folds:
        train, val = df.iloc[fold.train_idx], df.iloc[fold.val_idx]
        train_counts, val_counts = (
            _class_counts(train["Class"]),
            _class_counts(val["Class"]),
        )
        coverage = []
        for side, counts in (("training", train_counts), ("validation", val_counts)):
            for cls, count in counts.items():
                if count == 0:
                    coverage.append(
                        f"fold {fold.number} {side} window has no Class {cls} rows"
                    )
        problems.extend(coverage)
        fold_reports.append(
            {
                "fold": fold.number,
                "train": {
                    "rows": len(train),
                    "time_min": float(train["Time"].min()),
                    "time_max": float(train["Time"].max()),
                    "class_counts": train_counts,
                },
                "validation": {
                    "rows": len(val),
                    "time_min": float(val["Time"].min()),
                    "time_max": float(val["Time"].max()),
                    "class_counts": val_counts,
                },
                "both_classes_in_both_windows": not coverage,
                "class_coverage_problems": coverage,
                "identical_records_validation_vs_training": {
                    "with_time": _overlap(df, fold, _FEATURES),
                    "without_time": _overlap(df, fold, _FEATURES_NO_TIME),
                },
            }
        )
        if fold_reports[-1]["identical_records_validation_vs_training"]["with_time"][
            "validation_rows_with_match_in_training"
        ]:
            raise ProtocolError(
                f"fold {fold.number}: records identical including Time cross the boundary"
            )
    return {
        "schema_version": 1,
        "scope": "development partition only; the test set was only hashed",
        "development": manifest["development"],
        "test_integrity": {**manifest["test"], "used_for": "SHA-256 check only"},
        "reserved_test_cutoff_time": manifest["cutoff_time"],
        "protocol": {
            "type": "expanding-window temporal folds",
            "n_folds": N_FOLDS,
            "initial_train_fraction": INITIAL_TRAIN_FRACTION,
            "validation_block_fraction": round(
                (1 - INITIAL_TRAIN_FRACTION) / N_FOLDS, 6
            ),
            "boundary_rule": (
                "Boundary j is the Time of the row at position round(n * target "
                "fraction) in Time order; every row with Time >= boundary is in "
                "the later block, so rows sharing a Time are never split. Class "
                "is not used to choose boundaries."
            ),
            "development_rows": n,
            "block_start_times": starts,
            "target_block_rows": [
                int(np.floor(INITIAL_TRAIN_FRACTION * n + 0.5)),
                *[int(np.floor(n * (1 - INITIAL_TRAIN_FRACTION) / N_FOLDS + 0.5))]
                * N_FOLDS,
            ],
        },
        "checks": {**checks, "all_passed": True},
        "folds": fold_reports,
        "all_folds_have_both_classes_in_both_windows": not problems,
        "class_coverage_problems": problems,
    }


def _markdown(report: dict) -> str:
    lines = [
        "# Temporal validation report (development only)",
        "",
        (
            f"- Development: {report['development']['rows']} rows, "
            f"SHA-256 `{report['development']['sha256']}`"
        ),
        (
            f"- Reserved test cutoff Time: {report['reserved_test_cutoff_time']:g} "
            "(test only hashed)"
        ),
        f"- Block start Times: {report['protocol']['block_start_times']}",
        f"- Protocol checks passed: {report['checks']['all_passed']}",
        (
            f"- Both classes in every window: "
            f"{report['all_folds_have_both_classes_in_both_windows']}"
        ),
        "",
        (
            "| Fold | Train rows | Train Class 0/1 | Val rows | Val Class 0/1 | "
            "Val Time range | Same record elsewhere (no Time) |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for f in report["folds"]:
        tr, va = f["train"], f["validation"]
        ov = f["identical_records_validation_vs_training"]["without_time"]
        lines.append(
            f"| {f['fold']} | {tr['rows']} | "
            f"{tr['class_counts']['0']}/{tr['class_counts']['1']} | {va['rows']} | "
            f"{va['class_counts']['0']}/{va['class_counts']['1']} | "
            f"{va['time_min']:g}-{va['time_max']:g} | "
            f"{ov['validation_rows_with_match_in_training']} |"
        )
    for problem in report["class_coverage_problems"]:
        lines.append(f"\nPROBLEM: {problem}")
    lines.append("")
    return "\n".join(lines)


def check_outputs_do_not_overwrite_inputs(
    input_path: Path,
    metadata_path: Path,
    output_dir: Path,
    names: tuple[str, ...] = (REPORT_JSON, REPORT_MD),
    extra_protected: dict[str, Path] | None = None,
) -> None:
    """Refuse output paths that are the manifest, an input or a partition.

    ``extra_protected`` adds further input files (label -> path). Paths are
    compared with ``same_path``, so symbolic and hard links to an input are
    refused too. Nothing is written here; call this before writing anything.
    """
    protected = {"input": input_path, "manifest": metadata_path}
    protected.update(extra_protected or {})
    try:
        manifest = json.loads(metadata_path.read_text(encoding="utf-8"))
        for part in ("development", "test"):
            protected[f"{part} partition"] = (
                metadata_path.parent / manifest[part]["file"]
            )
    except (OSError, ValueError, KeyError, TypeError):
        pass  # unreadable manifest is reported later; still protect what we know
    for name in names:
        for label, path in protected.items():
            if same_path(path, output_dir / name):
                raise ProtocolError(
                    f"output {output_dir / name} is the {label}; "
                    "choose a different --output-dir"
                )


def generate_report(
    input_path: str | Path,
    metadata_path: str | Path = DEFAULT_METADATA,
    output_dir: str | Path = DEFAULT_REPORT_DIR,
) -> dict:
    """Verify the manifest, build the folds and write the report files."""
    metadata_path, output_dir = Path(metadata_path), Path(output_dir)
    # Before reading the data and before writing either report file.
    check_outputs_do_not_overwrite_inputs(Path(input_path), metadata_path, output_dir)
    df, folds = development_folds(input_path, metadata_path)
    manifest = verify_manifest(metadata_path)
    report = build_report(df, folds, manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / REPORT_JSON).write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / REPORT_MD).write_text(_markdown(report), encoding="utf-8")
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.validation",
        description="Build and verify the temporal validation folds on development.",
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="the registered development partition"
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = generate_report(args.input, args.metadata, args.output_dir)
    except (RegisteredInputError, ValidationError, FoldError, ProtocolError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc}: {exc.filename}", file=sys.stderr)
        return EXIT_UNREADABLE
    for f in report["folds"]:
        print(
            f"Fold {f['fold']}: train={f['train']['rows']} "
            f"validation={f['validation']['rows']}"
        )
    print(f"Report: {args.output_dir / REPORT_JSON}")
    if not report["all_folds_have_both_classes_in_both_windows"]:
        for problem in report["class_coverage_problems"]:
            print(f"WARNING: {problem}", file=sys.stderr)
        return EXIT_CLASS_COVERAGE
    print("OK: protocol checks passed; both classes present in every window")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
