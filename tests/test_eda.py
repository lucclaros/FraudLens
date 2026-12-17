import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fraudlens.eda import EdaInputError, resolve_development, run_eda
from fraudlens.reserve import reserve_test
from tests.conftest import synthetic_rows, write_dataset

ROOT = Path(__file__).resolve().parent.parent
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def reserved(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(range(200)))
    out = tmp_path / "splits"
    reserve_test(src, out)
    return src, out


def test_accepts_registered_development(reserved):
    _, out = reserved
    dev = resolve_development(out / "development.csv", out / "split_metadata.json")
    assert dev == (out / "development.csv").resolve()


def test_rejects_test_full_csv_and_copies(reserved, tmp_path):
    src, out = reserved
    meta = out / "split_metadata.json"
    with pytest.raises(EdaInputError, match="test set"):
        resolve_development(out / "test.csv", meta)
    with pytest.raises(EdaInputError, match="full CSV"):
        resolve_development(src, meta)
    copy = tmp_path / "copy.csv"
    shutil.copy(out / "test.csv", copy)
    with pytest.raises(EdaInputError):
        resolve_development(copy, meta)


def test_rejects_modified_development(reserved):
    _, out = reserved
    with (out / "development.csv").open("a", encoding="utf-8") as handle:
        handle.write(",".join(["0"] * 31) + "\n")
    with pytest.raises(EdaInputError, match="SHA-256"):
        resolve_development(out / "development.csv", out / "split_metadata.json")


def test_rejects_missing_metadata(tmp_path):
    with pytest.raises(EdaInputError, match="metadata not found"):
        resolve_development(tmp_path / "d.csv", tmp_path / "none.json")


def test_outputs_generated(reserved, tmp_path):
    _, out = reserved
    eda_dir = tmp_path / "eda"
    summary = run_eda(out / "development.csv", eda_dir)
    assert summary["shape"] == {"rows": 160, "columns": 31}
    assert sum(summary["class_counts"].values()) == 160
    for name in (
        "class_distribution",
        "amount_distribution",
        "time_distribution",
        "v_features_boxplots",
        "v_class_mean_differences",
    ):
        png = eda_dir / "plots" / f"{name}.png"
        assert png.read_bytes()[:8] == PNG
    for name in (
        "class_distribution",
        "amount_summary",
        "time_summary",
        "v_features_summary",
        "v_class_mean_differences",
    ):
        assert (eda_dir / "tables" / f"{name}.csv").stat().st_size > 0
    loaded = json.loads((eda_dir / "summary.json").read_text(encoding="utf-8"))
    assert loaded["scope"] == "development partition only"
    assert (eda_dir / "summary.md").read_text(encoding="utf-8").startswith("# EDA")


def test_summary_is_reproducible(reserved, tmp_path):
    _, out = reserved
    a = run_eda(out / "development.csv", tmp_path / "a")
    b = run_eda(out / "development.csv", tmp_path / "b")
    assert a == b
    assert (tmp_path / "a" / "tables" / "v_features_summary.csv").read_bytes() == (
        tmp_path / "b" / "tables" / "v_features_summary.csv"
    ).read_bytes()


def test_single_class_development_still_runs(tmp_path):
    rows = [{**r, "Class": "0"} for r in synthetic_rows(range(50))]
    src = write_dataset(tmp_path / "all.csv", rows)
    out = tmp_path / "splits"
    reserve_test(src, out)
    summary = run_eda(out / "development.csv", tmp_path / "eda")
    assert summary["shape"]["rows"] == 40
    assert summary["class_counts"] == {"0": 40}


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraudlens.eda", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_cli_accepts_development_rejects_others(reserved, tmp_path):
    src, out = reserved
    meta = str(out / "split_metadata.json")
    eda_dir = str(tmp_path / "eda")
    ok = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        meta,
        "--output-dir",
        eda_dir,
    )
    assert ok.returncode == 0 and ok.stderr == ""
    assert "OK: EDA on development partition (160 rows" in ok.stdout
    for rejected in (out / "test.csv", src):
        bad = run_cli(
            "--input",
            str(rejected),
            "--metadata",
            meta,
            "--output-dir",
            str(tmp_path / "no"),
        )
        assert bad.returncode == 1 and bad.stdout == ""
        assert bad.stderr.startswith("REJECTED:")
    assert not (tmp_path / "no").exists()


def _strict_load(path):
    def refuse(token):
        raise AssertionError(f"non-standard JSON constant {token}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=refuse)


def _write_rows(tmp_path, rows):
    return write_dataset(tmp_path / "dev.csv", rows)


def test_constant_v_features_with_both_classes(tmp_path):
    rows = [
        {**r, **{f"V{k}": "0" for k in range(1, 29)}} for r in synthetic_rows(range(20))
    ]
    summary = run_eda(_write_rows(tmp_path, rows), tmp_path / "eda")
    loaded = _strict_load(tmp_path / "eda" / "summary.json")
    assert summary["class_counts"] == loaded["class_counts"]
    assert loaded["v_features"]["largest_abs_std_mean_difference"] is None
    assert loaded["v_features"]["max_abs_correlation_between_v_features"] is None
    assert loaded["majority_to_minority_ratio"] is not None
    assert any("not available" in n for n in loaded["notes"])
    assert "v_features.largest_abs_std_mean_difference" in loaded["unavailable_fields"]
    assert (
        tmp_path / "eda" / "plots" / "v_class_mean_differences.png"
    ).stat().st_size > 0


def test_single_development_row(tmp_path):
    rows = synthetic_rows([5])
    summary = run_eda(_write_rows(tmp_path, rows), tmp_path / "eda")
    loaded = _strict_load(tmp_path / "eda" / "summary.json")
    assert summary["shape"]["rows"] == 1
    assert loaded["amount"]["all"]["std"] is None
    assert loaded["amount"]["all"]["skew"] is None
    assert loaded["amount"]["all"]["mean"] is not None  # defined values stay numeric
    assert loaded["majority_to_minority_ratio"] is None
    assert "amount.all.std" in loaded["unavailable_fields"]
    text = (tmp_path / "eda" / "summary.md").read_text(encoding="utf-8")
    assert "not available" in text and "nan" not in text.lower()


def test_all_amounts_zero(tmp_path):
    rows = [{**r, "Amount": "0"} for r in synthetic_rows(range(30))]
    run_eda(_write_rows(tmp_path, rows), tmp_path / "eda")
    loaded = _strict_load(tmp_path / "eda" / "summary.json")
    assert loaded["quality"]["zero_amount_rows"] == 30
    assert any("No positive Amount" in n for n in loaded["notes"])
    assert (tmp_path / "eda" / "plots" / "amount_distribution.png").read_bytes()[
        :8
    ] == PNG


def test_single_positive_amount_value(tmp_path):
    rows = [{**r, "Amount": "5"} for r in synthetic_rows(range(30))]
    run_eda(_write_rows(tmp_path, rows), tmp_path / "eda")
    assert (tmp_path / "eda" / "plots" / "amount_distribution.png").stat().st_size > 0


def test_single_class_ratio_is_unavailable(tmp_path):
    rows = [{**r, "Class": "0"} for r in synthetic_rows(range(30))]
    run_eda(_write_rows(tmp_path, rows), tmp_path / "eda")
    loaded = _strict_load(tmp_path / "eda" / "summary.json")
    assert loaded["majority_to_minority_ratio"] is None
    assert "majority_to_minority_ratio" in loaded["unavailable_fields"]
    assert any("single class" in n for n in loaded["notes"])
    text = (tmp_path / "eda" / "summary.md").read_text(encoding="utf-8")
    assert "Majority-to-minority ratio: not available" in text


def test_regular_summary_is_strict_json_without_gaps(reserved, tmp_path):
    _, out = reserved
    run_eda(out / "development.csv", tmp_path / "eda")
    loaded = _strict_load(tmp_path / "eda" / "summary.json")
    assert loaded["notes"] == []
    assert loaded["unavailable_fields"] == []
