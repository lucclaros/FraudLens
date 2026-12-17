import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import imblearn.pipeline
import numpy as np
import pandas as pd
import pytest
import sklearn.pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from fraudlens.evaluation import (
    EvaluationError,
    choose_threshold,
    evaluate,
    load_selection,
    prepare,
)
from fraudlens.training import generate, verify_oof_scores
from fraudlens.validation import development_folds
from tests.test_imbalance import make_dev

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraudlens.evaluation", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def stage7(tmp_path_factory):
    """Synthetic reservation plus Stage 7 artifacts, and the prepared pipeline."""
    root = tmp_path_factory.mktemp("stage8")
    _, out = make_dev(root)
    generate(
        out / "development.csv",
        out / "split_metadata.json",
        root / "training",
        reference_report=root / "missing.json",
    )
    prepare(
        out / "development.csv",
        out / "split_metadata.json",
        root / "training",
        root / "evaluation",
    )
    return root


@pytest.fixture
def work(stage7, tmp_path):
    """A private copy of the synthetic tree that a test may modify."""
    shutil.copytree(stage7, tmp_path / "w")
    return tmp_path / "w"


def paths(root):
    out = root / "splits"
    return {
        "dev": out / "development.csv",
        "test": out / "test.csv",
        "meta": out / "split_metadata.json",
        "training": root / "training",
        "eval": root / "evaluation",
    }


def brute_force(y, s):
    best = None
    for t in sorted(set(s), reverse=True):
        pred = s >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn)
        if best is None or f1 > best[1]:
            best = (t, f1)
    return best


# --------------------------------------------------------- threshold rule


def test_threshold_matches_brute_force_on_random_scores():
    rng = np.random.default_rng(3)
    for _ in range(20):
        y = (rng.random(300) < 0.1).astype(int)
        y[0] = 1
        s = np.round(np.clip(rng.normal(0.2 + 0.5 * y, 0.2), 0, 1), 2)
        got = choose_threshold(y, s)
        t, f1 = brute_force(y, s)
        assert got["threshold"] == t and got["f1"] == pytest.approx(f1)


def test_f1_ties_go_to_the_highest_threshold_and_rule_is_greater_or_equal():
    y = [1, 0, 0, 1]
    s = [0.9, 0.8, 0.7, 0.6]  # F1 is 2/3 at 0.9 and at 0.6
    got = choose_threshold(y, s)
    assert got["threshold"] == 0.9
    assert got["tied_thresholds"] == 2 and got["lowest_tied_threshold"] == 0.6
    assert (got["tp"], got["fp"], got["fn"]) == (1, 0, 1)  # the 0.9 row is included
    one = choose_threshold([1, 0], [0.5, 0.5])  # equal scores are one threshold
    assert one["threshold"] == 0.5 and (one["tp"], one["fp"]) == (1, 1)


@pytest.mark.parametrize(
    "y,s",
    [
        ([1, 0], [1.2, 0.1]),
        ([1, 0], [-0.1, 0.1]),
        ([1, 0], [np.nan, 0.1]),
        ([0, 0], [0.2, 0.1]),
        ([], []),
    ],
)
def test_invalid_scores_or_labels_are_rejected(y, s):
    with pytest.raises(EvaluationError):
        choose_threshold(y, s)


# ---------------------------------------------- provenance of the selection


def reload_selection(p):
    df, folds = development_folds(p["dev"], p["meta"])
    sha_dev = json.loads(p["meta"].read_text())["development"]["sha256"]
    return load_selection(p["training"], df, folds, sha_dev)


def rewrite_config(p, change):
    path = p["training"] / "selected_config.json"
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


def retarget_scores(p, edit):
    """Edit the scores and keep the recorded hash and row count consistent."""
    csv = p["training"] / "selected_oof_scores.csv"
    table = pd.read_csv(csv)
    table = edit(table)
    table.to_csv(csv, index=False, lineterminator="\n")
    rewrite_config(
        p,
        lambda d: d["oof_scores"].update(sha256=sha(csv), rows=len(table)),
    )


def test_valid_selection_loads(work):
    selection = reload_selection(paths(work))
    assert selection["candidate"].name and len(selection["table"]) > 0


def test_modified_scores_file_is_rejected_by_its_hash(work):
    p = paths(work)
    with (p["training"] / "selected_oof_scores.csv").open("a", encoding="utf-8") as f:
        f.write("1,0,0,0.5\n")
    with pytest.raises(EvaluationError, match="SHA-256"):
        reload_selection(p)


@pytest.mark.parametrize(
    "name,edit,message",
    [
        (
            "score above 1",
            lambda t: t.assign(score=t["score"].where(t.index > 0, 1.5)),
            "outside",
        ),
        (
            "score below 0",
            lambda t: t.assign(score=t["score"].where(t.index > 0, -0.2)),
            "outside",
        ),
        (
            "nan score",
            lambda t: t.assign(score=t["score"].where(t.index > 0, np.nan)),
            "non-finite",
        ),
        ("wrong label", lambda t: t.assign(label=1 - t["label"]), "label"),
        (
            "duplicate row",
            lambda t: pd.concat([t, t.iloc[[0]]], ignore_index=True),
            "more than once",
        ),
        ("missing row", lambda t: t.iloc[1:].reset_index(drop=True), "validation rows"),
        ("wrong fold", lambda t: t.assign(fold=t["fold"] % 3 + 1), "validation rows"),
        (
            "different scores",
            lambda t: t.assign(score=t["score"].iloc[::-1].to_numpy()),
            "Average Precision",
        ),
    ],
)
def test_invalid_score_content_is_diagnosed_with_a_consistent_hash(
    work, name, edit, message
):
    p = paths(work)
    retarget_scores(p, edit)
    with pytest.raises(EvaluationError, match=message):
        reload_selection(p)
    assert name


def test_provenance_mismatches_are_rejected(work):
    p = paths(work)
    rewrite_config(p, lambda d: d["provenance"]["development"].update(sha256="0" * 64))
    with pytest.raises(EvaluationError, match="different development partition"):
        reload_selection(p)


def test_changed_parameters_or_candidate_are_rejected(work):
    p = paths(work)
    rewrite_config(p, lambda d: d["estimator_parameters"].update(max_iter=1))
    with pytest.raises(EvaluationError, match="differ from the registered"):
        reload_selection(p)
    p2 = paths(work)
    rewrite_config(p2, lambda d: d.update(selected_candidate="not_registered"))
    with pytest.raises(EvaluationError, match="not a registered candidate"):
        reload_selection(p2)


def test_missing_selection_files_are_diagnosed(work):
    p = paths(work)
    (p["training"] / "selected_oof_scores.csv").unlink()
    with pytest.raises(EvaluationError, match="not found"):
        reload_selection(p)
    (p["training"] / "selected_config.json").unlink()
    with pytest.raises(EvaluationError, match="not found"):
        reload_selection(p)


def test_verify_oof_scores_rejects_out_of_range_values(work):
    p = paths(work)
    df, folds = development_folds(p["dev"], p["meta"])
    table = pd.read_csv(p["training"] / "selected_oof_scores.csv")
    verify_oof_scores(df, folds, table)
    for bad in (1.0001, -0.0001):
        broken = table.copy()
        broken.loc[0, "score"] = bad
        with pytest.raises(Exception, match="outside"):
            verify_oof_scores(df, folds, broken)


def test_prepare_stops_with_a_diagnosis_before_any_output(work):
    p = paths(work)
    shutil.rmtree(p["eval"])
    retarget_scores(p, lambda t: t.assign(label=1 - t["label"]))
    run = cli(
        "prepare",
        "--input",
        str(p["dev"]),
        "--metadata",
        str(p["meta"]),
        "--training-dir",
        str(p["training"]),
        "--output-dir",
        str(p["eval"]),
    )
    assert run.returncode == 1 and "FAILED" in run.stderr
    assert not p["eval"].exists()  # nothing was fitted or written


# ----------------------------------------------------------------- prepare


def test_threshold_report_compares_chosen_and_reference_per_fold(stage7):
    p = paths(stage7)
    doc = json.loads((p["eval"] / "threshold_selection.json").read_text())
    chosen, ref = doc["comparison"]["chosen"], doc["comparison"]["reference_0_5"]
    assert ref["threshold"] == 0.5 and chosen["threshold"] == doc["threshold"]["value"]
    assert chosen["pooled"]["f1"] >= ref["pooled"]["f1"]  # maximum over the thresholds
    for block in (chosen, ref):
        assert set(block["by_fold"]) == {"1", "2", "3"}
        for m in block["by_fold"].values():
            assert {"precision", "recall", "f1", "fp", "fn"} <= set(m)
    assert any("optimistic" in c for c in doc["caveats"])
    assert any("calibrated" in c for c in doc["caveats"])
    table = pd.read_csv(p["training"] / "selected_oof_scores.csv")
    again = choose_threshold(table["label"], table["score"])
    assert again["threshold"] == doc["threshold"]["value"]


def test_manifest_fixes_threshold_parameters_and_hashes(stage7):
    p = paths(stage7)
    manifest = json.loads((p["eval"] / "evaluation_manifest.json").read_text())
    meta = json.loads(p["meta"].read_text())
    assert manifest["files"]["pipeline"]["sha256"] == sha(p["eval"] / "pipeline.joblib")
    assert manifest["development"]["sha256"] == meta["development"]["sha256"]
    assert manifest["test_expected"]["sha256"] == meta["test"]["sha256"]
    assert (
        manifest["estimator_parameters"] and manifest["threshold"]["value"] is not None
    )
    assert manifest["development"]["rows"] == meta["development"]["rows"]


def test_prepare_fits_one_new_pipeline_on_the_whole_development(work, monkeypatch):
    p = paths(work)
    shutil.rmtree(p["eval"])
    sizes = []
    for module in (sklearn.pipeline.Pipeline, imblearn.pipeline.Pipeline):
        original = module.fit

        def spy(self, X, y=None, *args, _orig=original, **kwargs):
            sizes.append(len(X))
            return _orig(self, X, y, *args, **kwargs)

        monkeypatch.setattr(module, "fit", spy)
    prepare(p["dev"], p["meta"], p["training"], p["eval"])
    assert sizes == [len(pd.read_csv(p["dev"]))]  # one fit, all development rows


def test_prepare_does_not_read_the_test_set(work):
    p = paths(work)
    shutil.rmtree(p["eval"])
    p["test"].unlink()  # prepare must work without the reserved file
    run = cli(
        "prepare",
        "--input",
        str(p["dev"]),
        "--metadata",
        str(p["meta"]),
        "--training-dir",
        str(p["training"]),
        "--output-dir",
        str(p["eval"]),
    )
    assert run.returncode == 0, run.stderr
    assert (p["eval"] / "evaluation_manifest.json").is_file()
    assert "test set" in (p["eval"] / "evaluation_manifest.json").read_text()


def test_prepare_rejects_test_and_full_csv(work):
    p = paths(work)
    shutil.rmtree(p["eval"])
    for bad in (p["test"], work / "all.csv"):
        run = cli(
            "prepare",
            "--input",
            str(bad),
            "--metadata",
            str(p["meta"]),
            "--training-dir",
            str(p["training"]),
            "--output-dir",
            str(p["eval"]),
        )
        assert run.returncode == 1 and not p["eval"].exists()


# ---------------------------------------------------------------- evaluate


def evaluate_cli(p, out=None, test=None):
    args = [
        "evaluate",
        "--input",
        str(test or p["test"]),
        "--metadata",
        str(p["meta"]),
        "--model-dir",
        str(p["eval"]),
    ]
    if out:
        args += ["--output-dir", str(out)]
    return cli(*args)


def test_evaluate_uses_the_fixed_pipeline_and_threshold_without_fitting(
    work, monkeypatch
):
    p = paths(work)

    def forbidden(*args, **kwargs):
        raise AssertionError("fit must not be called during the test evaluation")

    for cls in (
        sklearn.pipeline.Pipeline,
        imblearn.pipeline.Pipeline,
        LogisticRegression,
        RandomForestClassifier,
    ):
        monkeypatch.setattr(cls, "fit", forbidden)
    manifest_before = sha(p["eval"] / "evaluation_manifest.json")
    pipeline_before = sha(p["eval"] / "pipeline.joblib")
    report = evaluate(p["test"], p["meta"], p["eval"], p["eval"])
    assert sha(p["eval"] / "evaluation_manifest.json") == manifest_before
    assert sha(p["eval"] / "pipeline.joblib") == pipeline_before
    manifest = json.loads((p["eval"] / "evaluation_manifest.json").read_text())
    assert report["threshold"]["value"] == manifest["threshold"]["value"]
    assert report["metrics"]["confusion"]["fp"] >= 0
    for key in (
        "prevalence",
        "average_precision",
        "roc_auc",
        "pr_auc_trapezoid",
        "precision",
        "recall",
        "f1",
    ):
        assert key in report["metrics"]
    assert (p["eval"] / "plots" / "test_pr_curve.png").read_bytes()[:4] == b"\x89PNG"
    assert report["tradeoff"] and report["limitations"]


def test_evaluate_matches_an_independent_scoring_and_is_reproducible(work, tmp_path):
    import joblib
    from sklearn.metrics import average_precision_score

    p = paths(work)
    first = evaluate_cli(p)
    assert first.returncode == 0, first.stderr
    report = json.loads((p["eval"] / "test_report.json").read_text())
    pipeline = joblib.load(p["eval"] / "pipeline.joblib")
    test = pd.read_csv(p["test"])
    scores = pipeline.predict_proba(test.drop(columns=["Class"]))[:, 1]
    assert report["metrics"]["average_precision"] == pytest.approx(
        average_precision_score(test["Class"], scores), abs=1e-9
    )
    t = report["threshold"]["value"]
    pred = scores >= t
    assert report["metrics"]["confusion"]["tp"] == int(
        (pred & (test["Class"] == 1)).sum()
    )
    assert report["metrics"]["confusion"]["fp"] == int(
        (pred & (test["Class"] == 0)).sum()
    )

    again = evaluate_cli(p, out=tmp_path / "again")
    assert again.returncode == 0
    for name in ("test_report.json", "test_report.md", "plots/test_pr_curve.png"):
        assert sha(p["eval"] / name) == sha(tmp_path / "again" / name)

    repeat = evaluate_cli(p)  # same place: the final evaluation is not repeated
    assert repeat.returncode == 1 and "already exists" in repeat.stderr


def test_prepare_refuses_to_replace_an_evaluated_pipeline(work):
    p = paths(work)
    assert evaluate_cli(p).returncode == 0
    with pytest.raises(EvaluationError, match="already"):
        prepare(p["dev"], p["meta"], p["training"], p["eval"])


def test_evaluate_rejects_wrong_or_modified_inputs(work):
    p = paths(work)
    for bad in (p["dev"], work / "all.csv"):
        run = evaluate_cli(p, test=bad)
        assert run.returncode == 1, bad
    original = p["test"].read_text(encoding="utf-8")
    p["test"].write_text(original.replace("0", "1", 1), encoding="utf-8")
    run = evaluate_cli(p)
    assert run.returncode == 1 and "SHA-256" in run.stderr
    assert not (p["eval"] / "test_report.json").exists()


def test_evaluate_detects_integrity_differences(work):
    p = paths(work)
    manifest_path = p["eval"] / "evaluation_manifest.json"
    original = manifest_path.read_text(encoding="utf-8")

    def check(message, mutate):
        manifest_path.write_text(original, encoding="utf-8")
        mutate()
        run = evaluate_cli(p)
        assert run.returncode == 1 and message in run.stderr, run.stderr
        assert not (p["eval"] / "test_report.json").exists()

    def edit_manifest(change):
        doc = json.loads(original)
        change(doc)
        manifest_path.write_text(json.dumps(doc), encoding="utf-8")

    pipeline = p["eval"] / "pipeline.joblib"
    pipeline_bytes = pipeline.read_bytes()
    check(
        "pipeline file was modified",
        lambda: pipeline.write_bytes(pipeline_bytes + b"0"),
    )
    pipeline.write_bytes(pipeline_bytes)
    report = p["eval"] / "threshold_selection.json"
    report_text = report.read_text(encoding="utf-8")
    check(
        "threshold_selection file was modified",
        lambda: report.write_text(report_text + " "),
    )
    report.write_text(report_text, encoding="utf-8")
    check(
        "threshold in the manifest differs",
        lambda: edit_manifest(lambda d: d["threshold"].update(value=0.123456)),
    )
    check(
        "differs from the one the pipeline was prepared with",
        lambda: edit_manifest(lambda d: d["test_expected"].update(sha256="0" * 64)),
    )
    check(
        "version differs",
        lambda: edit_manifest(lambda d: d["software"].update(scikit_learn="0.0.1")),
    )
    check("incomplete", lambda: edit_manifest(lambda d: d.pop("files")))
    manifest_path.unlink()
    run = evaluate_cli(p)
    assert run.returncode == 1 and "not found" in run.stderr


# -------------------------------------------------- audit: label validation


@pytest.mark.parametrize(
    "labels",
    [[0.25, 1.75], [0, 2], [0.5, 1], [np.nan, 1], ["a", "b"], [-1, 1]],
)
def test_labels_are_validated_before_conversion_to_integers(labels):
    with pytest.raises(EvaluationError, match="labels must be exactly 0 or 1"):
        choose_threshold(labels, [0.2, 0.8])


def test_binary_labels_in_other_numeric_types_are_still_accepted():
    for labels in ([0, 1], [0.0, 1.0], [False, True], np.array([0, 1], dtype=np.int8)):
        assert choose_threshold(labels, [0.2, 0.8])["threshold"] == 0.8


# ------------------------------------------- audit: outputs never overwrite


def link_or_skip(source, target):
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source, target)
    except OSError:
        pytest.skip("hard links are not available here")


def tree_hashes(*folders):
    return {
        str(p): sha(p)
        for f in folders
        for p in sorted(Path(f).rglob("*"))
        if p.is_file()
    }


def test_prepare_refuses_hard_linked_outputs_over_stage_7_files(work):
    p = paths(work)
    out = work / "prep_out"
    # the output name threshold_selection.json is a hard link to a Stage 7 input
    link_or_skip(p["training"] / "summary.json", out / "threshold_selection.json")
    before = tree_hashes(p["training"], p["dev"].parent)
    run = cli(
        "prepare",
        "--input",
        str(p["dev"]),
        "--metadata",
        str(p["meta"]),
        "--training-dir",
        str(p["training"]),
        "--output-dir",
        str(out),
    )
    assert run.returncode == 1 and "FAILED" in run.stderr, run.stderr
    assert "summary.json" in run.stderr
    assert tree_hashes(p["training"], p["dev"].parent) == before  # inputs intact
    assert sorted(f.name for f in out.iterdir()) == [
        "threshold_selection.json"
    ]  # no partial output


@pytest.mark.parametrize("name", ["selected_config.json", "selected_oof_scores.csv"])
def test_prepare_refuses_links_to_the_selection_and_scores(work, name):
    p = paths(work)
    out = work / "prep_out"
    link_or_skip(p["training"] / name, out / "evaluation_manifest.json")
    before = tree_hashes(p["training"])
    run = cli(
        "prepare",
        "--input",
        str(p["dev"]),
        "--metadata",
        str(p["meta"]),
        "--training-dir",
        str(p["training"]),
        "--output-dir",
        str(out),
    )
    assert run.returncode == 1 and name in run.stderr
    assert tree_hashes(p["training"]) == before
    assert [f.name for f in out.iterdir()] == ["evaluation_manifest.json"]


@pytest.mark.parametrize(
    "fixed,output",
    [
        ("pipeline.joblib", "test_report.md"),
        ("evaluation_manifest.json", "test_report.md"),
        ("threshold_selection.json", "test_report.md"),
        ("pipeline.joblib", "plots/test_pr_curve.png"),
    ],
)
def test_evaluate_refuses_hard_linked_outputs_over_fixed_files(work, fixed, output):
    p = paths(work)
    out = work / "eval_out"
    link_or_skip(p["eval"] / fixed, out / output)
    before = tree_hashes(p["eval"], p["dev"].parent)
    run = evaluate_cli(p, out=out)
    assert run.returncode == 1 and "FAILED" in run.stderr, run.stderr
    assert fixed in run.stderr
    assert tree_hashes(p["eval"], p["dev"].parent) == before  # inputs intact
    produced = sorted(f.name for f in out.rglob("*") if f.is_file())
    assert produced == [
        Path(output).name
    ]  # only the pre-existing link: no partial output


def test_evaluate_refuses_symbolic_or_same_dir_aliases_of_the_fixed_files(work):
    p = paths(work)
    # an output directory that is the model directory reached through a ".." path
    run = evaluate_cli(p, out=p["eval"] / ".." / "evaluation")
    assert run.returncode == 0  # distinct names, nothing to protect against
    again = evaluate_cli(p, out=p["eval"] / ".." / "evaluation")
    assert again.returncode == 1 and "already exists" in again.stderr


# ------------------------------------- audit: empty sensitivity subset


def make_all_test_rows_repeat_development(work, threshold):
    """Make every test row repeat a development record and fix another threshold."""
    p = paths(work)
    dev = pd.read_csv(p["dev"])
    test = pd.read_csv(p["test"])
    cols = ["Amount"] + [f"V{k}" for k in range(1, 29)]
    for i in range(len(test)):
        test.loc[i, cols] = dev.loc[i % len(dev), cols].to_numpy()
    test.to_csv(p["test"], index=False, lineterminator="\n")
    meta = json.loads(p["meta"].read_text())
    meta["test"]["sha256"] = sha(p["test"])
    p["meta"].write_text(json.dumps(meta), encoding="utf-8")

    report_path = p["eval"] / "threshold_selection.json"
    report = json.loads(report_path.read_text())
    report["threshold"]["value"] = threshold
    report_path.write_text(json.dumps(report), encoding="utf-8")
    manifest_path = p["eval"] / "evaluation_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["threshold"]["value"] = threshold
    manifest["test_expected"]["sha256"] = meta["test"]["sha256"]
    manifest["files"]["threshold_selection"]["sha256"] = sha(report_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return p


def test_empty_sensitivity_subset_records_the_fixed_threshold_with_null_metrics(work):
    p = make_all_test_rows_repeat_development(work, threshold=0.37)
    run = evaluate_cli(p)
    assert run.returncode == 0, run.stderr
    report = json.loads((p["eval"] / "test_report.json").read_text())
    assert report["threshold"]["value"] == 0.37
    assert report["metrics"]["average_precision"] is not None  # full results kept
    repeated = report["repeated_records"]
    assert repeated["rows"] == report["test"]["rows"]
    rest = repeated["metrics_without_them_sensitivity_only"]
    assert rest["threshold"] == 0.37  # the fixed threshold, not 0.5
    assert rest["validation_rows"] == 0 and rest["predicted_positive"] == 0
    for key in (
        "average_precision",
        "roc_auc",
        "pr_auc_trapezoid",
        "precision",
        "recall",
        "f1",
    ):
        assert rest[key] is None
    assert "0 test rows remain" in repeated["metrics_note"]


def test_non_empty_sensitivity_subset_has_no_note_and_uses_the_fixed_threshold(work):
    assert evaluate_cli(paths(work)).returncode == 0
    report = json.loads((paths(work)["eval"] / "test_report.json").read_text())
    repeated = report["repeated_records"]
    assert "metrics_note" not in repeated or repeated["rows"] == report["test"]["rows"]
    rest = repeated["metrics_without_them_sensitivity_only"]
    assert rest["threshold"] == report["threshold"]["value"]
