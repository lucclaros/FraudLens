import subprocess
import sys
from pathlib import Path

import pytest

from fraudlens.ingestion import (
    EXPECTED_COLUMNS,
    ValidationError,
    main,
    validate_csv,
)

ROOT = Path(__file__).resolve().parent.parent
HEADER = list(EXPECTED_COLUMNS)


def make_row(**overrides: str) -> dict[str, str]:
    row = {c: "0.5" for c in HEADER}
    row["Time"] = "10"
    row["Amount"] = "12.34"
    row["Class"] = "0"
    row.update(overrides)
    return row


def write_csv(path, header=None, rows=None, encoding="utf-8", raw_lines=None):
    header = HEADER if header is None else header
    if raw_lines is None:
        rows = [make_row()] if rows is None else rows
        raw_lines = [",".join(r[c] for c in header) for r in rows]
    text = "\n".join([",".join(header), *raw_lines]) + "\n"
    path.write_bytes(text.encode(encoding))
    return path


def test_valid_file(tmp_path):
    path = write_csv(tmp_path / "a.csv", rows=[make_row(), make_row(Class="1")])
    result = validate_csv(path)
    assert result.rows == 2
    assert result.columns == 31


def test_file_unchanged(tmp_path):
    path = write_csv(tmp_path / "a.csv")
    before = path.read_bytes()
    validate_csv(path)
    assert path.read_bytes() == before


def test_reordered_columns(tmp_path):
    header = list(reversed(HEADER))
    path = write_csv(tmp_path / "a.csv", header=header, rows=[make_row()])
    assert validate_csv(path).rows == 1


def test_utf8_bom(tmp_path):
    path = write_csv(tmp_path / "a.csv", encoding="utf-8-sig")
    assert validate_csv(path).rows == 1


def test_quoted_label_accepted(tmp_path):
    row = ",".join("0.5" if c != "Class" else '"1"' for c in HEADER)
    path = write_csv(tmp_path / "a.csv", raw_lines=[row])
    assert validate_csv(path).rows == 1


def test_missing_file(tmp_path):
    with pytest.raises(OSError):
        validate_csv(tmp_path / "nope.csv")


def test_empty_file(tmp_path):
    path = tmp_path / "e.csv"
    path.write_bytes(b"")
    with pytest.raises(ValidationError, match="empty"):
        validate_csv(path)


def test_header_only(tmp_path):
    path = write_csv(tmp_path / "h.csv", rows=[])
    with pytest.raises(ValidationError, match="no data rows"):
        validate_csv(path)


def test_missing_column(tmp_path):
    header = [c for c in HEADER if c != "V7"]
    path = write_csv(tmp_path / "a.csv", header=header, rows=[make_row()])
    with pytest.raises(ValidationError, match="missing columns: V7"):
        validate_csv(path)


def test_duplicated_column(tmp_path):
    header = [*HEADER[:-1], "V1"]
    raw = [",".join(["0.5"] * len(header))]
    path = write_csv(tmp_path / "a.csv", header=header, raw_lines=raw)
    with pytest.raises(ValidationError, match="duplicated columns: 'V1'"):
        validate_csv(path)


def test_extra_column(tmp_path):
    header = [*HEADER, "Extra"]
    raw = [",".join(["0"] * len(header))]
    path = write_csv(tmp_path / "a.csv", header=header, raw_lines=raw)
    with pytest.raises(ValidationError, match="unexpected columns: 'Extra'"):
        validate_csv(path)


def test_short_row_reports_row(tmp_path):
    good = ",".join(make_row()[c] for c in HEADER)
    path = write_csv(tmp_path / "a.csv", raw_lines=[good, "1,2,3"])
    with pytest.raises(ValidationError, match="expected 31 fields, found 3") as e:
        validate_csv(path)
    assert e.value.row == 2


def test_long_row(tmp_path):
    good = ",".join(make_row()[c] for c in HEADER)
    path = write_csv(tmp_path / "a.csv", raw_lines=[good + ",9"])
    with pytest.raises(ValidationError, match="found 32"):
        validate_csv(path)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("", "empty cell"),
        ("   ", "empty cell"),
        ("abc", "not a number"),
        ("1_0", "not a number"),
        ("nan", "non-finite"),
        ("NaN", "non-finite"),
        ("inf", "non-finite"),
        ("-Infinity", "non-finite"),
        ("1e999", "non-finite"),
    ],
)
def test_bad_numeric_cell(tmp_path, value, match):
    path = write_csv(tmp_path / "a.csv", rows=[make_row(V3=value)])
    with pytest.raises(ValidationError, match=match) as e:
        validate_csv(path)
    assert e.value.row == 1
    assert e.value.column == "V3"


@pytest.mark.parametrize("column", ["Time", "Amount"])
def test_bad_time_or_amount(tmp_path, column):
    path = write_csv(tmp_path / "a.csv", rows=[make_row(**{column: "x"})])
    with pytest.raises(ValidationError) as e:
        validate_csv(path)
    assert e.value.column == column


@pytest.mark.parametrize("label", ["2", "-1", "0.0", "yes", ""])
def test_invalid_label(tmp_path, label):
    path = write_csv(tmp_path / "a.csv", rows=[make_row(Class=label)])
    with pytest.raises(ValidationError) as e:
        validate_csv(path)
    assert e.value.column == "Class"


def test_single_class_file_is_valid(tmp_path):
    path = write_csv(tmp_path / "a.csv", rows=[make_row(), make_row()])
    assert validate_csv(path).rows == 2


def test_invalid_utf8(tmp_path):
    path = tmp_path / "a.csv"
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ValidationError, match="UTF-8"):
        validate_csv(path)


def test_unclosed_quote_in_header_reports_header(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text('Time,"V1,V2\n0,0.1,0.2\n', encoding="utf-8")
    with pytest.raises(ValidationError, match="malformed header") as e:
        validate_csv(path)
    assert e.value.row is None
    proc = run_cli("--input", str(path))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "malformed header" in proc.stderr
    assert "data row" not in proc.stderr


def test_unclosed_quote_in_second_row_reports_row_2(tmp_path):
    good = ",".join(make_row()[c] for c in HEADER)
    bad = '1,"0.5,0.5'
    path = write_csv(tmp_path / "a.csv", raw_lines=[good, bad])
    with pytest.raises(ValidationError, match="malformed CSV") as e:
        validate_csv(path)
    assert e.value.row == 2
    proc = run_cli("--input", str(path))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "INVALID: data row 2: malformed CSV" in proc.stderr


def test_error_does_not_echo_record(tmp_path):
    path = write_csv(tmp_path / "a.csv", rows=[make_row(V3="abc", V4="SECRET99")])
    with pytest.raises(ValidationError) as e:
        validate_csv(path)
    assert "SECRET99" not in str(e.value)


def test_main_in_process(tmp_path, capsys):
    assert main(["--input", str(write_csv(tmp_path / "a.csv"))]) == 0
    out = capsys.readouterr()
    assert "validated 1 rows" in out.out
    assert out.err == ""


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraudlens.ingestion", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_cli_valid(tmp_path):
    path = write_csv(tmp_path / "a.csv", rows=[make_row(), make_row(Class="1")])
    proc = run_cli("--input", str(path))
    assert proc.returncode == 0
    assert proc.stdout.startswith("OK: validated 2 rows, 31 columns")
    assert proc.stderr == ""


def test_cli_invalid(tmp_path):
    path = write_csv(tmp_path / "a.csv", rows=[make_row(Class="7")])
    proc = run_cli("--input", str(path))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "INVALID: data row 1, column 'Class'" in proc.stderr


def test_cli_missing_file(tmp_path):
    proc = run_cli("--input", str(tmp_path / "nope.csv"))
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert proc.stderr.startswith("ERROR: cannot read")


def test_cli_missing_argument():
    proc = run_cli()
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert "--input" in proc.stderr
