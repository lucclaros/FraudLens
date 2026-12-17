import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fraudlens.reserve import RegisteredInputError, reserve_test
from fraudlens.validation import (
    Fold,
    FoldError,
    ProtocolError,
    block_starts,
    development_folds,
    generate_report,
    temporal_folds,
    verify_folds,
)
from tests.conftest import synthetic_rows, write_dataset

ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_dev(tmp_path, rows):
    """Reserve a test set from ``rows`` and return (full_csv, splits_dir)."""
    src = write_dataset(tmp_path / "all.csv", rows)
    out = tmp_path / "splits"
    reserve_test(src, out)
    return src, out


def regular_rows(n=250):
    # Dev = first 200 rows (Time 0..199); every fold has both classes.
    return synthetic_rows(range(n), fraud_every=5)


# ---------------------------------------------------------------- the function


def test_boundaries_and_sizes():
    times = np.arange(100)
    assert block_starts(times) == [40.0, 60.0, 80.0]
    folds = temporal_folds(times)
    assert [(len(f.train_idx), len(f.val_idx)) for f in folds] == [
        (40, 20),
        (60, 20),
        (80, 20),
    ]
    verify_folds(times, folds)


def test_ties_stay_together():
    # n=20: target positions 8, 12, 16; position 16 falls inside the ties at 14.
    times = [*range(15), 14, 14, 14, 18, 19]
    t = np.asarray(times)
    folds = temporal_folds(times)
    verify_folds(times, folds)
    assert block_starts(times) == [8.0, 12.0, 14.0]
    for f in folds:
        train, val = set(f.train_idx.tolist()), set(f.val_idx.tolist())
        assert not set(t[list(train)]) & set(t[list(val)])
        sides = {
            "train" if i in train else "val" if i in val else "later"
            for i in np.flatnonzero(t == 14).tolist()
        }
        assert len(sides) == 1  # all rows with Time 14 are on one side


def test_unsorted_input_gives_same_partition_of_times():
    base = np.arange(100)
    rng = np.random.default_rng(1)
    shuffled = rng.permutation(base)
    a, b = temporal_folds(base), temporal_folds(shuffled)
    for fa, fb in zip(a, b):
        assert sorted(base[fa.train_idx]) == sorted(shuffled[fb.train_idx])
        assert sorted(base[fa.val_idx]) == sorted(shuffled[fb.val_idx])
    verify_folds(shuffled, b)  # indices refer to the shuffled order


def test_expanding_and_val_blocks_disjoint():
    times = np.arange(200)
    folds = temporal_folds(times)
    assert set(folds[0].train_idx) < set(folds[1].train_idx) < set(folds[2].train_idx)
    vals = [set(f.val_idx) for f in folds]
    assert not (vals[0] & vals[1] or vals[0] & vals[2] or vals[1] & vals[2])


def test_too_many_ties_raises_instead_of_changing_strategy():
    with pytest.raises(FoldError):
        temporal_folds([5] * 30)
    with pytest.raises(FoldError):
        temporal_folds([1, 2])


def test_verify_detects_violations():
    times = np.arange(100)
    folds = temporal_folds(times)
    bad = [type(folds[0])(1, np.array([0, 1, 50]), np.array([50, 51]))] + folds[1:]
    with pytest.raises(ProtocolError):
        verify_folds(times, bad)


# ------------------------------------------------------- registered development


def test_development_folds_accepts_registered(tmp_path):
    _, out = make_dev(tmp_path, regular_rows())
    df, folds = development_folds(out / "development.csv", out / "split_metadata.json")
    assert len(df) == 200 and len(folds) == 3


def test_rejects_full_test_and_modified(tmp_path):
    src, out = make_dev(tmp_path, regular_rows())
    meta = out / "split_metadata.json"
    with pytest.raises(RegisteredInputError, match="test set"):
        development_folds(out / "test.csv", meta)
    with pytest.raises(RegisteredInputError, match="full CSV"):
        development_folds(src, meta)
    with (out / "development.csv").open("a", encoding="utf-8") as handle:
        handle.write(",".join(["0"] * 31) + "\n")
    with pytest.raises(RegisteredInputError, match="SHA-256"):
        development_folds(out / "development.csv", meta)


def test_modified_test_fails_integrity(tmp_path):
    _, out = make_dev(tmp_path, regular_rows())
    with (out / "test.csv").open("a", encoding="utf-8") as handle:
        handle.write("tamper\n")
    with pytest.raises(ProtocolError, match="test partition"):
        generate_report(
            out / "development.csv", out / "split_metadata.json", tmp_path / "rep"
        )
    assert not (tmp_path / "rep").exists()


# -------------------------------------------------------------------- report


def test_report_content_and_reproducibility(tmp_path):
    _, out = make_dev(tmp_path, regular_rows())
    meta = out / "split_metadata.json"
    before = (sha(out / "development.csv"), sha(out / "test.csv"), sha(meta))
    r1 = generate_report(out / "development.csv", meta, tmp_path / "r1")
    generate_report(out / "development.csv", meta, tmp_path / "r2")
    assert (tmp_path / "r1" / "temporal_cv_report.json").read_bytes() == (
        tmp_path / "r2" / "temporal_cv_report.json"
    ).read_bytes()
    assert (tmp_path / "r1" / "temporal_cv_report.md").read_bytes() == (
        tmp_path / "r2" / "temporal_cv_report.md"
    ).read_bytes()
    assert r1["development"]["sha256"] == sha(out / "development.csv")
    assert (
        r1["checks"]["all_passed"] and r1["all_folds_have_both_classes_in_both_windows"]
    )
    assert [f["train"]["rows"] for f in r1["folds"]] == [80, 120, 160]
    assert [f["validation"]["rows"] for f in r1["folds"]] == [40, 40, 40]
    for f in r1["folds"]:
        assert f["train"]["time_max"] < f["validation"]["time_min"]
    assert before == (sha(out / "development.csv"), sha(out / "test.csv"), sha(meta))
    loaded = json.loads(
        (tmp_path / "r1" / "temporal_cv_report.json").read_text("utf-8")
    )
    assert "test_integrity" in loaded and "class_counts" not in loaded["test_integrity"]


def test_report_has_no_test_labels(tmp_path):
    _, out = make_dev(tmp_path, regular_rows())
    r = generate_report(
        out / "development.csv", out / "split_metadata.json", tmp_path / "r"
    )
    assert set(r["test_integrity"]) == {
        "sha256",
        "rows",
        "matches_manifest",
        "used_for",
    }


def test_missing_class_is_reported_not_hidden(tmp_path):
    rows = synthetic_rows(range(250))
    for i, row in enumerate(rows):
        row["Class"] = "1" if i < 30 else "0"  # frauds only in the oldest rows
    _, out = make_dev(tmp_path, rows)
    r = generate_report(
        out / "development.csv", out / "split_metadata.json", tmp_path / "r"
    )
    assert not r["all_folds_have_both_classes_in_both_windows"]
    assert any(
        "fold 1 validation window has no Class 1" in p
        for p in r["class_coverage_problems"]
    )
    assert [f["fold"] for f in r["folds"]] == [1, 2, 3]  # strategy unchanged


def test_duplicates_overlap_and_same_time_do_not_cross(tmp_path):
    rows = regular_rows()
    rows[150] = {**rows[10], "Time": "150"}  # same features as row 10, later Time
    rows[151] = {**rows[150], "Time": "151"}
    rows[11] = {
        **rows[11],
        **{k: v for k, v in rows[12].items() if k != "Time"},
    }  # exact dup, other Time
    rows[12] = {**rows[12]}
    _, out = make_dev(tmp_path, rows)
    r = generate_report(
        out / "development.csv", out / "split_metadata.json", tmp_path / "r"
    )
    for f in r["folds"]:
        ident = f["identical_records_validation_vs_training"]
        assert ident["with_time"]["validation_rows_with_match_in_training"] == 0
    assert any(
        f["identical_records_validation_vs_training"]["without_time"][
            "validation_rows_with_match_in_training"
        ]
        > 0
        for f in r["folds"]
    )


def test_exact_duplicates_with_same_time_share_a_side(tmp_path):
    rows = regular_rows()
    boundary_time = 80  # fold 1 boundary for 200 dev rows
    rows[boundary_time - 1] = {**rows[boundary_time], "Time": str(boundary_time)}
    # two identical rows share Time=80 and must be together in every fold
    _, out = make_dev(tmp_path, rows)
    df, folds = development_folds(out / "development.csv", out / "split_metadata.json")
    idx = np.flatnonzero(df["Time"].to_numpy() == boundary_time)
    assert len(idx) >= 2
    for f in folds:
        assert len({bool(np.isin(i, f.val_idx)) for i in idx}) == 1


# ----------------------------------------------------------------------- CLI


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraudlens.validation", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_cli_ok_and_rejections(tmp_path):
    src, out = make_dev(tmp_path, regular_rows())
    meta = str(out / "split_metadata.json")
    rep = tmp_path / "rep"
    ok = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        meta,
        "--output-dir",
        str(rep),
    )
    assert ok.returncode == 0 and ok.stderr == ""
    assert "Fold 1: train=80 validation=40" in ok.stdout
    assert (rep / "temporal_cv_report.json").is_file()
    shutil.rmtree(rep)
    for bad in (out / "test.csv", src):
        proc = run_cli(
            "--input", str(bad), "--metadata", meta, "--output-dir", str(rep)
        )
        assert proc.returncode == 1 and proc.stdout == ""
        assert proc.stderr.startswith("FAILED:")
    assert not rep.exists()


def test_cli_class_coverage_exit_code(tmp_path):
    rows = synthetic_rows(range(250))
    for i, row in enumerate(rows):
        row["Class"] = "1" if i < 30 else "0"
    _, out = make_dev(tmp_path, rows)
    proc = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
        "--output-dir",
        str(tmp_path / "rep"),
    )
    assert proc.returncode == 3
    assert "WARNING: fold 1 validation window has no Class 1" in proc.stderr
    assert (tmp_path / "rep" / "temporal_cv_report.json").is_file()


# ------------------------------------------- full expanding-window verification


def _folds(times=None):
    times = np.arange(100) if times is None else times
    return times, temporal_folds(times)


def _replace(folds, k, train=None, val=None):
    f = folds[k]
    new = Fold(
        f.number,
        f.train_idx if train is None else np.asarray(train),
        f.val_idx if val is None else np.asarray(val),
    )
    return [*folds[:k], new, *folds[k + 1 :]]


def test_valid_protocol_still_passes_with_truthful_checks():
    times, folds = _folds()
    checks = verify_folds(times, folds)
    assert checks and all(checks.values())
    assert checks["training_windows_expanding_exactly"]


@pytest.mark.parametrize("folds", [[], None])
def test_empty_or_missing_folds_are_rejected(folds):
    times, full = _folds()
    folds = full[:2] if folds is None else folds
    with pytest.raises(ProtocolError, match="expected 3 folds"):
        verify_folds(times, folds)


def test_fold2_missing_a_row_of_fold1_validation_is_rejected():
    times, folds = _folds()
    train2 = folds[1].train_idx
    removed = folds[0].val_idx[0]
    broken = _replace(folds, 1, train=train2[train2 != removed])
    with pytest.raises(ProtocolError, match="exactly the training and validation"):
        verify_folds(times, broken)


def test_fold2_with_an_extra_row_is_rejected():
    times, folds = _folds()
    extra = folds[2].val_idx[0]
    broken = _replace(folds, 1, train=np.append(folds[1].train_idx, extra))
    with pytest.raises(ProtocolError):
        verify_folds(times, broken)


def test_validation_block_missing_a_row_is_rejected():
    times, folds = _folds()
    broken = _replace(folds, 2, val=folds[2].val_idx[1:])
    with pytest.raises(ProtocolError, match="protocol blocks|same Time"):
        verify_folds(times, broken)


def test_swapped_or_misnumbered_folds_are_rejected():
    times, folds = _folds()
    with pytest.raises(ProtocolError, match="numbered"):
        verify_folds(times, [folds[1], folds[0], folds[2]])


def test_repeated_or_out_of_range_indices_are_rejected():
    times, folds = _folds()
    with pytest.raises(ProtocolError, match="repeated"):
        verify_folds(
            times,
            _replace(folds, 0, val=np.append(folds[0].val_idx, folds[0].val_idx[0])),
        )
    with pytest.raises(ProtocolError, match="out of range"):
        verify_folds(times, _replace(folds, 0, val=np.append(folds[0].val_idx, 1000)))


def test_blocks_that_are_not_the_protocol_blocks_are_rejected():
    # Internally consistent expanding folds, but with boundaries off the protocol.
    times = np.arange(100)
    block = np.searchsorted([30, 55, 85], times, side="right")
    shifted = [
        Fold(k, np.flatnonzero(block < k), np.flatnonzero(block == k))
        for k in (1, 2, 3)
    ]
    with pytest.raises(ProtocolError, match="protocol blocks"):
        verify_folds(times, shifted)


def test_same_time_rows_split_across_blocks_are_rejected():
    times = np.array([*range(15), 14, 14, 14, 18, 19])
    folds = temporal_folds(times)
    moved = np.flatnonzero(times == 14)[0]
    assert moved in folds[2].val_idx  # the Time-14 rows form part of fold 3 validation
    broken = _replace(folds, 2, val=folds[2].val_idx[folds[2].val_idx != moved])
    with pytest.raises(ProtocolError, match="same Time"):
        verify_folds(times, broken)


# ----------------------------------- reports never overwrite their own inputs


def _hashes(folder):
    return {p.name: sha(p) for p in sorted(Path(folder).iterdir()) if p.is_file()}


def _rewrite_manifest(meta_path, part, new_name):
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    data[part]["file"] = new_name
    meta_path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@pytest.mark.parametrize("equivalent", [False, True])
@pytest.mark.parametrize(
    ("scenario", "collides"),
    [
        ("manifest_json", "temporal_cv_report.json"),
        ("manifest_md", "temporal_cv_report.md"),
        ("development_json", "temporal_cv_report.json"),
        ("test_md", "temporal_cv_report.md"),
    ],
)
def test_cli_refuses_reports_that_overwrite_inputs(
    tmp_path, scenario, collides, equivalent
):
    _, out = make_dev(tmp_path, regular_rows())
    meta = out / "split_metadata.json"
    dev = out / "development.csv"
    if scenario.startswith("manifest"):
        meta = meta.rename(out / collides)
    elif scenario.startswith("development"):
        dev = dev.rename(out / collides)
        _rewrite_manifest(meta, "development", collides)
    else:
        (out / "test.csv").rename(out / collides)
        _rewrite_manifest(meta, "test", collides)
    before = _hashes(out)
    target = out / ".." / out.name if equivalent else out
    proc = run_cli(
        "--input", str(dev), "--metadata", str(meta), "--output-dir", str(target)
    )
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert "choose a different --output-dir" in proc.stderr
    assert _hashes(out) == before  # inputs intact, no partial report written


def test_cli_refuses_hard_link_to_the_manifest(tmp_path):
    import os

    _, out = make_dev(tmp_path, regular_rows())
    reports = tmp_path / "reports"
    reports.mkdir()
    try:
        os.link(out / "split_metadata.json", reports / "temporal_cv_report.json")
    except OSError:
        pytest.skip("hard links not available")
    before = (_hashes(out), _hashes(reports))
    proc = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
        "--output-dir",
        str(reports),
    )
    assert proc.returncode == 1 and "is the manifest" in proc.stderr
    assert (_hashes(out), _hashes(reports)) == before
    assert not (reports / "temporal_cv_report.md").exists()
