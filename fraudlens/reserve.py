"""Temporal test reservation for the Credit Card Fraud Detection CSV.

The most recent ~20% of transactions by ``Time`` is reserved as a test set
before any EDA. The rule uses only ``Time``: ``Class`` is never read for the
split or for the checks, and no label statistics of the test set are computed.
All rows with ``Time`` equal to the cutoff stay together in the test set.

The original CSV is never modified. Partitions and metadata are written to a
local, git-ignored directory (``data/splits`` by default).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from fraudlens.ingestion import EXPECTED_COLUMNS, ValidationError, validate_csv

DEFAULT_INPUT = Path("data/raw/creditcard.csv")
DEFAULT_OUTPUT_DIR = Path("data/splits")
DEFAULT_TEST_FRACTION = 0.2
DEVELOPMENT_FILE = "development.csv"
TEST_FILE = "test.csv"
METADATA_FILE = "split_metadata.json"
SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREADABLE = 2

# Columns compared when looking for identical records. Class is excluded.
_FEATURE_COLUMNS = tuple(c for c in EXPECTED_COLUMNS if c != "Class")
_FEATURE_COLUMNS_NO_TIME = tuple(c for c in _FEATURE_COLUMNS if c != "Time")


class ReserveError(Exception):
    """The reservation could not be made or failed an integrity check."""


class RegisteredInputError(Exception):
    """The input is not the registered development partition."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        return header, list(reader)


def _write_rows(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _cutoff(times: list[float], test_fraction: float) -> tuple[float, int]:
    """Return the cutoff Time and the target number of test rows."""
    n = len(times)
    target = round(n * test_fraction)
    if target < 1 or target >= n:
        raise ReserveError(
            f"test fraction {test_fraction} leaves an empty partition for {n} rows"
        )
    cutoff = sorted(times)[n - target]
    if cutoff <= min(times):
        raise ReserveError("cutoff equals the first Time: development would be empty")
    return cutoff, target


def _keys(header: list[str], rows: list[list[str]], indices: list[int]):
    """Per-row identity keys over feature columns, with and without Time."""
    position = {name: header.index(name) for name in _FEATURE_COLUMNS}
    with_time, without_time = [], []
    for i in indices:
        row = rows[i]
        with_time.append(tuple(float(row[position[c]]) for c in _FEATURE_COLUMNS))
        without_time.append(
            tuple(float(row[position[c]]) for c in _FEATURE_COLUMNS_NO_TIME)
        )
    return with_time, without_time


def _cross_matches(dev_keys: list[tuple], test_keys: list[tuple]) -> dict[str, int]:
    dev_set = set(dev_keys)
    matching = [k for k in test_keys if k in dev_set]
    return {
        "test_rows_with_match_in_development": len(matching),
        "distinct_matching_records": len(set(matching)),
    }


def build_reservation(
    input_path: Path, test_fraction: float
) -> tuple[dict, list[str], list[list[str]], list[list[str]]]:
    """Validate the CSV and compute the partitions without writing anything."""
    if not 0 < test_fraction < 1:
        raise ReserveError("test fraction must be between 0 and 1 (exclusive)")
    result = validate_csv(input_path)
    header, rows = _read_rows(input_path)
    time_index = header.index("Time")
    times = [float(r[time_index]) for r in rows]
    cutoff, target = _cutoff(times, test_fraction)

    dev_idx = [i for i, t in enumerate(times) if t < cutoff]
    test_idx = [i for i, t in enumerate(times) if t >= cutoff]

    # Integrity checks: disjoint, complete, strictly ordered in time.
    if set(dev_idx) & set(test_idx):
        raise ReserveError("partitions overlap")
    if len(dev_idx) + len(test_idx) != len(rows):
        raise ReserveError("partitions do not cover every row")
    max_dev = max(times[i] for i in dev_idx)
    min_test = min(times[i] for i in test_idx)
    if not max_dev < min_test:
        raise ReserveError("a development row is not older than the test set")

    dev_rows = [rows[i] for i in dev_idx]
    test_rows = [rows[i] for i in test_idx]
    dev_with, dev_without = _keys(header, rows, dev_idx)
    test_with, test_without = _keys(header, rows, test_idx)

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "file_name": input_path.name,
            "sha256": sha256_file(input_path),
            "rows": result.rows,
        },
        "rule": (
            "Most recent test_fraction of rows by Time; all rows with Time >= "
            "cutoff_time are in the test set. Class is not used."
        ),
        "test_fraction": test_fraction,
        "target_test_rows": target,
        "cutoff_time": cutoff,
        "development": {
            "file": DEVELOPMENT_FILE,
            "rows": len(dev_rows),
            "max_time": max_dev,
        },
        "test": {"file": TEST_FILE, "rows": len(test_rows), "min_time": min_test},
        "checks": {
            "disjoint": True,
            "covers_all_rows": True,
            "max_development_time_below_min_test_time": True,
        },
        "identical_records_across_sets": {
            "compared_columns": "Time, Amount, V1..V28 (Class excluded)",
            "with_time": _cross_matches(dev_with, test_with),
            "compared_columns_without_time": "Amount, V1..V28 (Class excluded)",
            "without_time": _cross_matches(dev_without, test_without),
            "note": (
                "Matches without Time are possible repetitions, not necessarily "
                "the same transaction."
            ),
        },
    }
    return metadata, header, dev_rows, test_rows


def resolve_registered_development(
    input_path: Path,
    metadata_path: Path,
    purpose: str,
    error_cls: type[Exception] = RegisteredInputError,
) -> Path:
    """Return the input path if it is the registered development partition.

    The path must match the manifest and the file's SHA-256 must equal the
    recorded one. The full CSV, the reserved test set and any modified or other
    file are rejected with ``error_cls``.
    """
    if not metadata_path.is_file():
        raise error_cls(
            f"reservation metadata not found: {metadata_path}. "
            "Run python -m fraudlens.reserve first."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    base = metadata_path.parent
    dev = (base / metadata["development"]["file"]).resolve()
    test = (base / metadata["test"]["file"]).resolve()
    given = input_path.resolve()
    if given == test:
        raise error_cls(f"the reserved test set cannot be used for {purpose}")
    if given != dev:
        raise error_cls(
            "only the registered development partition is accepted "
            f"(expected {metadata['development']['file']} next to the metadata); "
            "the full CSV and other files are rejected"
        )
    if sha256_file(dev) != metadata["development"]["sha256"]:
        raise error_cls(
            "development partition does not match the SHA-256 recorded in the "
            "reservation metadata"
        )
    return dev


def same_path(a: Path, b: Path) -> bool:
    """True if both paths name the same file (links, case and ``..`` included)."""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(a.resolve()) == os.path.normcase(b.resolve())


def reserve_test(
    input_path: str | Path,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    force: bool = False,
) -> dict:
    """Create (or confirm) the reserved partitions and return the metadata."""
    input_path, output_dir = Path(input_path), Path(output_dir)
    metadata_path = output_dir / METADATA_FILE
    dev_path, test_path = output_dir / DEVELOPMENT_FILE, output_dir / TEST_FILE
    # Checked before reading or writing anything, and regardless of ``force``.
    for target in (dev_path, test_path, metadata_path):
        if same_path(input_path, target):
            raise ReserveError(
                f"output {target} is the input file; choose a different --output-dir"
            )
    metadata, header, dev_rows, test_rows = build_reservation(input_path, test_fraction)

    if metadata_path.exists() and not force:
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        same = all(
            existing.get(k) == metadata[k]
            for k in ("source", "test_fraction", "cutoff_time", "rule")
        ) and (
            existing.get("development", {}).get("rows") == len(dev_rows)
            and existing.get("test", {}).get("rows") == len(test_rows)
        )
        if not same:
            raise ReserveError(
                f"{metadata_path} already records a different reservation; "
                "pass --force to replace it"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(dev_path, header, dev_rows)
    _write_rows(test_path, header, test_rows)
    metadata["development"]["sha256"] = sha256_file(dev_path)
    metadata["test"]["sha256"] = sha256_file(test_path)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.reserve",
        description="Reserve the most recent part of the dataset (by Time) as test.",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument(
        "--force", action="store_true", help="replace a different existing reservation"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        meta = reserve_test(args.input, args.output_dir, args.test_fraction, args.force)
    except (ValidationError, ReserveError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc}: {exc.filename}", file=sys.stderr)
        return EXIT_UNREADABLE
    dev, test = meta["development"], meta["test"]
    cross = meta["identical_records_across_sets"]
    print(
        f"OK: development={dev['rows']} rows, test={test['rows']} rows, "
        f"cutoff Time={meta['cutoff_time']:g}"
    )
    print(
        "Identical records across sets (Class excluded): "
        f"with Time={cross['with_time']['test_rows_with_match_in_development']}, "
        f"without Time={cross['without_time']['test_rows_with_match_in_development']} "
        "test rows"
    )
    print(f"Metadata: {args.output_dir / METADATA_FILE}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
