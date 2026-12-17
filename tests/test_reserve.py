import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from fraudlens.ingestion import ValidationError
from fraudlens.reserve import ReserveError, reserve_test
from tests.conftest import synthetic_rows, write_dataset

ROOT = Path(__file__).resolve().parent.parent


def read_times(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return [float(r["Time"]) for r in csv.DictReader(handle)]


def test_sizes_disjoint_and_ordered(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(range(100)))
    meta = reserve_test(src, tmp_path / "out")
    dev = read_times(tmp_path / "out" / "development.csv")
    test = read_times(tmp_path / "out" / "test.csv")
    assert (len(dev), len(test)) == (80, 20)
    assert meta["development"]["rows"] == 80 and meta["test"]["rows"] == 20
    assert max(dev) < min(test)
    assert not set(dev) & set(test)
    assert meta["cutoff_time"] == 80


def test_tie_at_boundary_stays_together(tmp_path):
    times = [1, 2, 3, 4, 5, 6, 7, 7, 7, 8]  # target 2 rows would split the 7s
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(times))
    meta = reserve_test(src, tmp_path / "out")
    dev = read_times(tmp_path / "out" / "development.csv")
    test = read_times(tmp_path / "out" / "test.csv")
    assert test == [7, 7, 7, 8]
    assert 7 not in dev
    assert meta["target_test_rows"] == 2 and meta["test"]["rows"] == 4


def test_split_ignores_class(tmp_path):
    a = write_dataset(tmp_path / "a.csv", synthetic_rows(range(50), fraud_every=3))
    b = write_dataset(tmp_path / "b.csv", synthetic_rows(range(50), fraud_every=50))
    ma = reserve_test(a, tmp_path / "oa")
    mb = reserve_test(b, tmp_path / "ob")
    assert ma["cutoff_time"] == mb["cutoff_time"]
    assert ma["development"]["rows"] == mb["development"]["rows"]
    assert read_times(tmp_path / "oa" / "test.csv") == read_times(
        tmp_path / "ob" / "test.csv"
    )


def test_reproducible(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(range(60)))
    m1 = reserve_test(src, tmp_path / "o1")
    m2 = reserve_test(src, tmp_path / "o2")
    assert m1 == m2
    assert (tmp_path / "o1" / "test.csv").read_bytes() == (
        tmp_path / "o2" / "test.csv"
    ).read_bytes()
    # Re-running over an existing identical reservation is accepted.
    assert reserve_test(src, tmp_path / "o1") == m1


def test_metadata_has_no_label_information(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(range(60)))
    reserve_test(src, tmp_path / "out")
    text = (tmp_path / "out" / "split_metadata.json").read_text(encoding="utf-8")
    meta = json.loads(text)
    assert len(meta["source"]["sha256"]) == 64
    assert "Class=" not in text and "fraud" not in text.lower()


def test_source_unchanged(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(range(40)))
    before = src.read_bytes()
    reserve_test(src, tmp_path / "out")
    assert src.read_bytes() == before


def test_identical_records_across_sets(tmp_path):
    rows = synthetic_rows(range(10))
    rows[9] = {**rows[0], "Time": "9"}  # same features as row 0, later Time
    src = write_dataset(tmp_path / "all.csv", rows)
    cross = reserve_test(src, tmp_path / "out")["identical_records_across_sets"]
    assert cross["with_time"]["test_rows_with_match_in_development"] == 0
    assert cross["without_time"]["test_rows_with_match_in_development"] == 1


def test_class_is_excluded_from_comparison(tmp_path):
    rows = synthetic_rows(range(10))
    rows[9] = {**rows[1], "Time": "9", "Class": "1"}  # row 1 has Class 0
    src = write_dataset(tmp_path / "all.csv", rows)
    cross = reserve_test(src, tmp_path / "out")["identical_records_across_sets"]
    assert cross["without_time"]["test_rows_with_match_in_development"] == 1


def test_refuses_different_existing_reservation(tmp_path):
    out = tmp_path / "out"
    reserve_test(write_dataset(tmp_path / "a.csv", synthetic_rows(range(50))), out)
    other = write_dataset(tmp_path / "b.csv", synthetic_rows(range(50), seed=5))
    with pytest.raises(ReserveError, match="--force"):
        reserve_test(other, out)
    assert reserve_test(other, out, force=True)["source"]["file_name"] == "b.csv"


def test_invalid_csv_and_fraction(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        reserve_test(bad, tmp_path / "out")
    good = write_dataset(tmp_path / "g.csv", synthetic_rows(range(10)))
    with pytest.raises(ReserveError):
        reserve_test(good, tmp_path / "out", test_fraction=1.5)


def test_all_same_time_is_rejected(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows([5] * 10))
    with pytest.raises(ReserveError, match="empty"):
        reserve_test(src, tmp_path / "out")


def test_cli(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(range(50)))
    run = lambda *a: subprocess.run(
        [sys.executable, "-m", "fraudlens.reserve", *a],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    ok = run("--input", str(src), "--output-dir", str(tmp_path / "out"))
    assert ok.returncode == 0 and ok.stderr == ""
    assert "development=40 rows, test=10 rows" in ok.stdout
    bad = run(
        "--input", str(tmp_path / "missing.csv"), "--output-dir", str(tmp_path / "o2")
    )
    assert bad.returncode == 2 and bad.stdout == ""
    invalid = tmp_path / "inv.csv"
    invalid.write_text("x\n1\n", encoding="utf-8")
    inv = run("--input", str(invalid), "--output-dir", str(tmp_path / "o3"))
    assert inv.returncode == 1 and inv.stdout == "" and "FAILED" in inv.stderr


def _sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.parametrize("name", ["development.csv", "test.csv", "split_metadata.json"])
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("equivalent", [False, True])
def test_cli_refuses_output_that_is_the_input(tmp_path, name, force, equivalent):
    folder = tmp_path / "work"
    folder.mkdir()
    src = write_dataset(folder / name, synthetic_rows(range(50)))
    before = _sha(src)
    out = folder / ".." / "work" if equivalent else folder
    args = ["--input", str(src), "--output-dir", str(out)]
    if force:
        args.append("--force")
    proc = subprocess.run(
        [sys.executable, "-m", "fraudlens.reserve", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "is the input file" in proc.stderr
    assert _sha(src) == before
    assert [p.name for p in folder.iterdir()] == [name]  # no partial outputs


def test_output_dir_not_created_on_collision(tmp_path):
    src = write_dataset(tmp_path / "development.csv", synthetic_rows(range(50)))
    with pytest.raises(ReserveError, match="is the input file"):
        reserve_test(src, tmp_path, force=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["development.csv"]
