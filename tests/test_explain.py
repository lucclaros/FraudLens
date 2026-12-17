import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import shap
import sklearn.pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from fraudlens.evaluation import prepare
from fraudlens.explain import (
    EXPECTED_FEATURES,
    OUTPUT_NAMES,
    RECONSTRUCTION_TOLERANCE,
    ExplainError,
    check_reconstruction,
    choose_local_rows,
    decision,
    explain,
    feature_names,
)
from fraudlens.preprocessing import build_preprocessor
from fraudlens.training import default_candidates, generate
from tests.test_imbalance import make_dev

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = {c.name: c for c in default_candidates()}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraudlens.explain", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def build_tree(root, names):
    _, out = make_dev(root)
    generate(
        out / "development.csv",
        out / "split_metadata.json",
        root / "training",
        reference_report=root / "missing.json",
        candidates=[CANDIDATES[n] for n in names],
    )
    prepare(
        out / "development.csv",
        out / "split_metadata.json",
        root / "training",
        root / "evaluation",
    )
    return root


@pytest.fixture(scope="module")
def forest_tree(tmp_path_factory):
    return build_tree(
        tmp_path_factory.mktemp("s9"), ["rf_max_depth_8", "rf_max_depth_16"]
    )


@pytest.fixture(scope="module")
def logistic_tree(tmp_path_factory):
    return build_tree(tmp_path_factory.mktemp("s9lr"), ["logreg_balanced_alpha_0.1"])


@pytest.fixture
def work(forest_tree, tmp_path):
    shutil.copytree(forest_tree, tmp_path / "w")
    return tmp_path / "w"


def paths(root):
    out = root / "splits"
    return {
        "dev": out / "development.csv",
        "test": out / "test.csv",
        "meta": out / "split_metadata.json",
        "eval": root / "evaluation",
        "out": root / "explain",
    }


def args(p, **extra):
    base = {
        "--input": p["dev"],
        "--metadata": p["meta"],
        "--model-dir": p["eval"],
        "--output-dir": p["out"],
        "--sample-size": 120,
        "--background-size": 30,
    }
    base.update(extra)
    return [str(x) for kv in base.items() for x in kv]


def tree_hashes(*folders):
    return {
        str(p): sha(p)
        for f in folders
        for p in sorted(Path(f).rglob("*"))
        if p.is_file()
    }


def run_explain(p, **kw):
    return explain(p["dev"], p["meta"], p["eval"], p["out"], **kw)


SMALL = {"background_size": 30, "sample_size": 120, "fraud_sample_size": 10}


# ---------------------------------------------------- reconstruction and names


def test_contributions_plus_base_value_reconstruct_every_score(work):
    p = paths(work)
    report = run_explain(p, **SMALL)
    rec = report["reconstruction"]
    assert rec["max_error"] <= rec["tolerance"] == RECONSTRUCTION_TOLERANCE
    assert rec["rows_checked"] > 0
    for case in report["local"]:
        if case.get("row_position") is None:
            continue
        total = case["base_value"] + sum(case["contributions"].values())
        assert total == pytest.approx(case["score"], abs=RECONSTRUCTION_TOLERANCE)
        assert case["reconstructed_score"] == pytest.approx(case["score"], abs=1e-6)


def test_independent_explainer_agrees_with_the_saved_pipeline_score(work):
    p = paths(work)
    report = run_explain(p, **SMALL)
    pipeline = joblib.load(p["eval"] / "pipeline.joblib")
    dev = pd.read_csv(p["dev"])
    case = next(c for c in report["local"] if c.get("row_position") is not None)
    row = dev.iloc[[case["row_position"]]].drop(columns=["Class"])
    score = pipeline.predict_proba(row)[0, 1]
    assert score == pytest.approx(case["score"], abs=1e-9)
    X = np.asarray(pipeline[:-1].transform(row), dtype=float)
    background = np.asarray(
        pipeline[:-1].transform(
            dev.iloc[report["background"]["row_positions"]].drop(columns=["Class"])
        ),
        dtype=float,
    )
    explainer = shap.TreeExplainer(
        pipeline.named_steps["model"],
        data=background,
        feature_perturbation="interventional",
        model_output="raw",
    )
    values = np.asarray(explainer.shap_values(X, check_additivity=False))[0, :, 1]
    assert dict(zip(report["feature_names"], values, strict=True)) == pytest.approx(
        case["contributions"], abs=1e-6
    )


def test_reconstruction_failure_is_reported_not_ignored():
    with pytest.raises(ExplainError, match="tolerance"):
        check_reconstruction(0.1, np.array([[0.2, 0.2]]), np.array([0.9]), "case")
    assert (
        check_reconstruction(0.1, np.array([[0.2, 0.2]]), np.array([0.5]), "ok") < 1e-12
    )


def test_contributions_are_aligned_with_the_preprocessor_output_names(work):
    p = paths(work)
    report = run_explain(p, **SMALL)
    assert report["feature_names"] == EXPECTED_FEATURES
    for case in report["local"]:
        if case.get("row_position") is not None:
            assert set(case["contributions"]) == set(EXPECTED_FEATURES)
    # in the synthetic data only V1 separates the classes, so it must dominate
    top = report["global"]["top_features"][0]
    assert top["feature"] == "V1"
    for c in report["local"]:
        if c.get("role") == "highest_score":
            biggest = max(c["contributions"], key=lambda k: abs(c["contributions"][k]))
            assert biggest == "V1"
    table = pd.read_csv(p["out"] / "global_importance.csv")
    assert table["feature"].iloc[0] == "V1" and len(table) == len(EXPECTED_FEATURES)


def test_a_preprocessor_with_other_output_names_is_refused():
    other = build_preprocessor("no_time")
    df = pd.DataFrame({c: [0.0, 1.0] for c in EXPECTED_FEATURES})
    other.fit(df)
    with pytest.raises(ExplainError, match="expected"):
        feature_names(other)


# ------------------------------------------------------------ the decision


def test_local_rows_and_decisions_follow_the_threshold_exactly():
    scores = np.array([0.0, 0.2, 0.4, 0.4, 0.5, 0.5, 1.0])
    picks = {c["role"]: c["row_position"] for c in choose_local_rows(scores, 0.5)}
    assert picks["lowest_score"] == 0 and picks["highest_score"] == 6
    assert picks["nearest_below_threshold"] == 2  # tie: lowest position
    assert picks["nearest_at_or_above_threshold"] == 4  # score == threshold is flagged
    assert decision(0.5, 0.5).startswith("Class 1")
    assert decision(0.4999999, 0.5).startswith("Class 0")


def test_a_missing_side_of_the_threshold_is_reported_not_invented():
    only_low = {c["role"]: c for c in choose_local_rows(np.array([0.1, 0.2]), 0.9)}
    assert only_low["nearest_at_or_above_threshold"]["row_position"] is None
    assert "no row" in only_low["nearest_at_or_above_threshold"]["note"]
    only_high = {c["role"]: c for c in choose_local_rows(np.array([0.7, 0.8]), 0.5)}
    assert only_high["nearest_below_threshold"]["row_position"] is None


def test_report_decisions_match_the_saved_threshold(work):
    p = paths(work)
    report = run_explain(p, **SMALL)
    manifest = json.loads((p["eval"] / "evaluation_manifest.json").read_text())
    t = manifest["threshold"]["value"]
    assert report["threshold"] == t
    cases = [c for c in report["local"] if c.get("row_position") is not None]
    assert {c["role"] for c in cases} >= {"lowest_score", "highest_score"}
    for c in cases:
        assert c["threshold"] == t
        assert c["decision"].startswith("Class 1") == (c["score"] >= t)
        if c["role"] == "nearest_below_threshold":
            assert c["score"] < t
        if c["role"] == "nearest_at_or_above_threshold":
            assert c["score"] >= t


# ----------------------------------------------- integrity of the artifacts


def test_modified_pipeline_threshold_or_development_are_rejected(work):
    p = paths(work)
    pipeline = p["eval"] / "pipeline.joblib"
    original = pipeline.read_bytes()
    pipeline.write_bytes(original + b"0")
    run = cli(*args(p))
    assert run.returncode == 1 and "pipeline file was modified" in run.stderr
    assert not p["out"].exists()
    pipeline.write_bytes(original)

    report = p["eval"] / "threshold_selection.json"
    text = report.read_text(encoding="utf-8")
    report.write_text(text + " ", encoding="utf-8")
    run = cli(*args(p))
    assert run.returncode == 1 and "threshold_selection file was modified" in run.stderr
    report.write_text(text, encoding="utf-8")

    dev = p["dev"]
    dev_text = dev.read_text(encoding="utf-8")
    dev.write_text(dev_text.replace("0", "1", 1), encoding="utf-8")
    run = cli(*args(p))
    assert run.returncode == 1 and "SHA-256" in run.stderr
    assert not p["out"].exists()


def test_test_set_and_full_csv_are_rejected(work):
    p = paths(work)
    for bad in (p["test"], work / "all.csv"):
        run = cli(*args(p, **{"--input": bad}))
        assert run.returncode == 1 and not p["out"].exists(), bad
    assert "test set" in cli(*args(p, **{"--input": p["test"]})).stderr


def test_manifest_with_a_different_development_hash_is_rejected(work):
    p = paths(work)
    manifest = p["eval"] / "evaluation_manifest.json"
    doc = json.loads(manifest.read_text())
    doc["development"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    run = cli(*args(p))
    assert run.returncode == 1 and not p["out"].exists()


def test_non_forest_pipeline_is_refused(logistic_tree, tmp_path):
    shutil.copytree(logistic_tree, tmp_path / "w")
    p = paths(tmp_path / "w")
    run = cli(*args(p))
    assert run.returncode == 1 and "Random Forest" in run.stderr
    assert not p["out"].exists()


def test_outputs_cannot_overwrite_the_fixed_files_even_through_hard_links(work):
    p = paths(work)
    p["out"].mkdir()
    try:
        os.link(p["eval"] / "pipeline.joblib", p["out"] / "explanation_report.md")
    except OSError:
        pytest.skip("hard links are not available here")
    before = tree_hashes(p["eval"], p["dev"].parent)
    run = cli(*args(p))
    assert run.returncode == 1 and "pipeline.joblib" in run.stderr
    assert tree_hashes(p["eval"], p["dev"].parent) == before
    assert [f.name for f in p["out"].iterdir()] == ["explanation_report.md"]


# --------------------------------------------- no test, no retraining


def test_works_without_the_test_file_and_keeps_the_stage_8_artifacts(work, monkeypatch):
    p = paths(work)
    p["test"].unlink()  # the explanation must not need (or open) the test set
    before = tree_hashes(p["eval"], p["dev"].parent)

    def forbidden(*a, **k):
        raise AssertionError("the model must not be retrained")

    for cls in (sklearn.pipeline.Pipeline, RandomForestClassifier, LogisticRegression):
        monkeypatch.setattr(cls, "fit", forbidden)
    report = run_explain(p, **SMALL)
    assert report["reconstruction"]["rows_checked"] > 0
    assert tree_hashes(p["eval"], p["dev"].parent) == before  # pipeline, threshold kept
    assert {
        str(f.relative_to(p["out"])).replace("\\", "/")
        for f in p["out"].rglob("*")
        if f.is_file()
    } == set(OUTPUT_NAMES)


def test_cli_is_reproducible_and_records_seed_and_reference_set(work):
    p = paths(work)
    first = cli(*args(p))
    assert first.returncode == 0, first.stderr
    assert first.stderr == ""  # no progress bar noise
    other = dict(p, out=work / "explain2")
    assert cli(*args(other)).returncode == 0
    for name in OUTPUT_NAMES:
        assert sha(p["out"] / name) == sha(other["out"] / name), name
    report = json.loads((p["out"] / "explanation_report.json").read_text())
    assert report["seed"] == 42 and report["background"]["rows"] == 30
    assert len(report["background"]["row_positions"]) == 30
    assert report["scores_are_in_sample"] is True
    text = " ".join(report["caveats"])
    for phrase in ("not what causes fraud", "anonymised PCA", "not calibrated"):
        assert phrase in text
    changed = dict(p, out=work / "explain3")
    assert cli(*args(changed, **{"--seed": 7})).returncode == 0
    again = json.loads((changed["out"] / "explanation_report.json").read_text())
    assert again["seed"] == 7
    assert again["background"]["row_positions"] != report["background"]["row_positions"]


# ------------------------------------------------ audit: options validation


@pytest.mark.parametrize(
    "option,value,fragment",
    [
        ("--sample-size", "0", "--sample-size must be a positive integer"),
        ("--sample-size", "-3", "--sample-size must be a positive integer"),
        ("--background-size", "0", "--background-size must be a positive integer"),
        ("--background-size", "-1", "--background-size must be a positive integer"),
        ("--seed", "-1", "--seed must be a non-negative integer"),
    ],
)
def test_cli_rejects_invalid_options_before_loading_anything(
    work, option, value, fragment
):
    p = paths(work)
    # a modified pipeline would be reported first if the model were verified first
    (p["eval"] / "pipeline.joblib").write_bytes(b"not a pipeline")
    run = cli(*args(p, **{option: value}))
    assert run.returncode == 1 and fragment in run.stderr, run.stderr
    assert "Traceback" not in run.stderr and "pipeline" not in run.stderr
    assert not p["out"].exists()  # nothing written


def test_cli_accepts_seed_zero(work):
    p = paths(work)
    assert cli(*args(p, **{"--seed": 0})).returncode == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"sample_size": 0},
        {"background_size": 0},
        {"fraud_sample_size": 0},
        {"sample_size": 2.5},
        {"seed": "7"},
        {"background_size": True},
    ],
)
def test_direct_explain_calls_validate_their_options_too(work, kwargs):
    p = paths(work)
    with pytest.raises(ExplainError, match="must be"):
        run_explain(p, **{**SMALL, **kwargs})
    assert not p["out"].exists()


# ------------------------------------------- audit: effective reference size


def test_all_selected_reference_rows_are_used_and_the_base_value_matches(work):
    p = paths(work)
    report = run_explain(p, **{**SMALL, "background_size": 150})
    assert report["background"]["rows"] == 150
    assert report["background"]["rows_used_by_explainer"] == 150
    pipeline = joblib.load(p["eval"] / "pipeline.joblib")
    dev = pd.read_csv(p["dev"])
    rows = dev.iloc[report["background"]["row_positions"]].drop(columns=["Class"])
    mean_score = float(pipeline.predict_proba(rows)[:, 1].mean())
    assert len(set(report["background"]["row_positions"])) == 150
    assert report["reconstruction"]["base_value"] == pytest.approx(mean_score, abs=1e-9)
    assert report["background"]["mean_score"] == pytest.approx(mean_score, abs=1e-9)
    assert report["reconstruction"]["tolerance"] == RECONSTRUCTION_TOLERANCE
    assert report["reconstruction"]["max_error"] <= RECONSTRUCTION_TOLERANCE


# -------------------------------------- audit: descriptions match the run


def test_report_text_uses_the_seed_and_reference_size_of_the_run(work):
    p = paths(work)
    run = cli(*args(p, **{"--seed": 7, "--background-size": 30}))
    assert run.returncode == 0, run.stderr
    report = json.loads((p["out"] / "explanation_report.json").read_text())
    markdown = (p["out"] / "explanation_report.md").read_text()
    assert report["seed"] == 7 and report["background"]["rows"] == 30
    joined = " ".join(report["caveats"])
    assert "30 development rows, seed 7" in joined
    assert "100 development rows" not in joined and "seed 42" not in joined
    assert "seed 7" in markdown and "background 30 development rows" in markdown
    assert "seed 42" not in markdown and "100 development rows" not in markdown
    for caveat in report["caveats"]:
        assert caveat in markdown  # the Markdown carries exactly the JSON notes
    assert f"Sample: {report['global']['sample_rows']} random" in markdown
