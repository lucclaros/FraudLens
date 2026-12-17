"""Structural validation of the Credit Card Fraud Detection CSV.

The validator only checks structure and value types. It never modifies the
input file, never corrects values and never drops rows. Duplicate analysis and
temporal ordering are deliberately out of scope (see docs/DECISIONS.md).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

EXPECTED_COLUMNS: tuple[str, ...] = (
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
    "Class",
)
LABEL_COLUMN = "Class"
VALID_LABELS = frozenset({"0", "1"})

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_UNREADABLE = 2

_MAX_SHOWN = 20


class ValidationError(Exception):
    """The CSV does not satisfy the structural contract."""

    def __init__(
        self, message: str, *, row: int | None = None, column: str | None = None
    ) -> None:
        super().__init__(message)
        self.message = message
        self.row = row
        self.column = column

    def __str__(self) -> str:
        location = []
        if self.row is not None:
            location.append(f"data row {self.row}")
        if self.column is not None:
            location.append(f"column {self.column!r}")
        if location:
            return f"{', '.join(location)}: {self.message}"
        return self.message


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of a successful validation."""

    path: Path
    rows: int
    columns: int


def _shown(value: str) -> str:
    value = value if len(value) <= _MAX_SHOWN else value[:_MAX_SHOWN] + "..."
    return repr(value)


def _check_header(header: list[str]) -> list[str]:
    counts = Counter(header)
    duplicated = sorted(name for name, n in counts.items() if n > 1)
    missing = [c for c in EXPECTED_COLUMNS if c not in counts]
    extra = sorted(name for name in counts if name not in EXPECTED_COLUMNS)
    problems = []
    if missing:
        problems.append(f"missing columns: {', '.join(missing)}")
    if duplicated:
        problems.append(f"duplicated columns: {', '.join(map(repr, duplicated))}")
    if extra:
        problems.append(f"unexpected columns: {', '.join(map(repr, extra))}")
    if problems:
        raise ValidationError("invalid header (" + "; ".join(problems) + ")")
    return header


def _check_number(value: str, row: int, column: str) -> None:
    if value.strip() == "":
        raise ValidationError("empty cell", row=row, column=column)
    try:
        number = float(value) if "_" not in value else None
    except ValueError:
        number = None
    if number is None:
        raise ValidationError(f"not a number: {_shown(value)}", row=row, column=column)
    if not math.isfinite(number):
        raise ValidationError(
            f"non-finite value: {_shown(value)}", row=row, column=column
        )


def _check_row(header: list[str], fields: list[str], row: int) -> None:
    if len(fields) != len(header):
        raise ValidationError(
            f"expected {len(header)} fields, found {len(fields)}", row=row
        )
    for column, value in zip(header, fields):
        if column == LABEL_COLUMN:
            if value.strip() == "":
                raise ValidationError("empty cell", row=row, column=column)
            if value not in VALID_LABELS:
                raise ValidationError(
                    f"label must be 0 or 1, found {_shown(value)}",
                    row=row,
                    column=column,
                )
        else:
            _check_number(value, row, column)


def validate_csv(path: str | Path) -> ValidationResult:
    """Validate the CSV at ``path`` and return a summary.

    Raises ``ValidationError`` for contract violations and ``OSError`` when the
    file cannot be opened or read.
    """
    path = Path(path)
    rows = 0
    header_read = False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, None)
            if header is None:
                raise ValidationError("file is empty (no header)")
            header_read = True
            _check_header(header)
            for fields in reader:
                rows += 1
                _check_row(header, fields, rows)
    except UnicodeDecodeError as exc:
        raise ValidationError(f"file is not valid UTF-8 ({exc.reason})") from exc
    except csv.Error as exc:
        if not header_read:
            raise ValidationError(f"malformed header: {exc}") from exc
        # ``rows`` counts the data rows read so far, so the failing one is next.
        raise ValidationError(f"malformed CSV: {exc}", row=rows + 1) from exc
    if rows == 0:
        raise ValidationError("file has a header but no data rows")
    return ValidationResult(path=path, rows=rows, columns=len(header))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.ingestion",
        description="Validate the structure of a Credit Card Fraud Detection CSV.",
    )
    parser.add_argument("--input", required=True, type=Path, help="path to the CSV")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: parse arguments, print, and return an exit code."""
    args = _build_parser().parse_args(argv)
    try:
        result = validate_csv(args.input)
    except ValidationError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return EXIT_INVALID
    except OSError as exc:
        print(
            f"ERROR: cannot read {args.input}: {exc.strerror or exc}", file=sys.stderr
        )
        return EXIT_UNREADABLE
    print(
        f"OK: validated {result.rows} rows, {result.columns} columns in {result.path}"
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
