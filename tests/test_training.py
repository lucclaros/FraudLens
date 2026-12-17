import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraudlens.preprocessing import build_preprocessor
from fraudlens.training import (
    OOF_CSV,
    OUTPUT_NAMES,
    REFERENCE_CANDIDATE,
    ProtocolError,
    SelectionError,
    advantage_over,
    build_candidate,
    candidate_rows,
    default_candidates,
    generate,
    load_oof_scores,
    oof_table,
    plan_runs,
    run_all,
    run_fold,
    select_candidate,
    verify_oof_scores,
)
from fraudlens.validation import development_folds
from tests.test_imbalance import make_dev

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = {c.name: c for c in default_candidates()}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tree(folder):
    return {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }


def run_cli(module, *args):
    return subprocess.run(
        [sys.executable, "-m", f"fraudlens.{module}", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def _args(out, rep, *extra):
    return [
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
        "--output-dir",
        str(rep),
        *extra,
    ]


@pytest.fixture
def dev(tmp_path):
    _, out = make_dev(tmp_path)
    return development_folds(out / "development.csv", out / "split_metadata.json")


def row(name, ap, valid=True, complexity=None):
    return {
        "candidate": name,
        "complexity": complexity or [0, 0, 1.0, name],
        "valid": valid,
        "problems": [] if valid else ["fold 2: failed (boom)"],
        "ap_by_fold": dict(enumerate(ap, start=1)),
        "mean_ap": round(float(np.mean(ap)), 10) if valid else None,
    }


# ------------------------------------------------- grid and duplicate runs


def test_registered_grid_and_duplicates_are_not_trained_twice():
    grid = {c.name: c for c in default_candidates() if c.role == "grid"}
    assert [
        grid[f"logreg_balanced_alpha_{a}"].params["alpha"] for a in (0.1, 1.0, 10.0)
    ]
    for name, depth in (("rf_max_depth_8", 8), ("rf_max_depth_16", 16)):
        p = grid[name].params
        assert p["max_depth"] == depth and p["n_estimators"] == 100
        assert p["min_samples_leaf"] == 5 and p["max_features"] == "sqrt"
        assert p["class_weight"] == "balanced" and p["random_state"] == 42
    for a in (0.1, 10.0):  # only alpha differs from the reference
        p = {**CANDIDATES[f"logreg_balanced_alpha_{a}"].params}
        assert p.pop("alpha") == a
        q = {**CANDIDATES[REFERENCE_CANDIDATE].params}
        q.pop("alpha")
        assert p == q
    to_train, aliases = plan_runs(default_candidates())
    assert aliases == {"logreg_balanced_alpha_1.0": REFERENCE_CANDIDATE}
    assert len(to_train) == len(default_candidates()) - 1


def test_every_candidate_and_fold_gets_a_new_pipeline(dev):
    df, folds = dev
    built = []

    def factory(candidate):
        model = build_candidate(candidate)
        built.append((candidate.name, model))  # keep alive so ids stay unique
        return model

    results, _, aliases = run_all(df, folds, default_candidates(), factory)
    assert len(built) == (len(default_candidates()) - 1) * len(folds)
    assert len({id(m) for _, m in built}) == len(built)  # no object reused
    dup = [r for r in results if r["candidate"] == "logreg_balanced_alpha_1.0"]
    assert [r["duplicate_of"] for r in dup] == [REFERENCE_CANDIDATE] * 3
    assert aliases


# ----------------------------------------------------- fit versus validation


def test_fitting_sees_only_training_rows_and_scoring_only_validation(dev):
    df, folds = dev
    seen = []

    class Spy(LogisticRegression):
        def fit(self, X, y, *args, **kwargs):
            seen.append(("fit", len(X)))
            return super().fit(X, y, *args, **kwargs)

        def predict_proba(self, X):
            seen.append(("predict", len(X)))
            return super().predict_proba(X)

    def factory(candidate):
        return Pipeline(
            [
                ("preprocess", build_preprocessor("base")),
                ("model", Spy(**candidate.params)),
            ]
        )

    for fold in folds:
        seen.clear()
        entry, scores = run_fold(
            df, fold, CANDIDATES["logreg_balanced_alpha_0.1"], factory
        )
        assert seen == [("fit", len(fold.train_idx)), ("predict", len(fold.val_idx))]
        assert entry["status"] == "ok" and len(scores) == len(fold.val_idx)
        times = df["Time"].to_numpy()
        assert times[fold.train_idx].max() < times[fold.val_idx].min()
        assert entry["validation"]["rows"] == len(fold.val_idx)


# ------------------------------------------------------- failed candidates


def test_failed_and_unconverged_candidates_are_recorded_and_not_selectable(dev):
    df, folds = dev

    def factory(candidate):
        if candidate.name == "rf_max_depth_8":
            raise RuntimeError("boom")
        if candidate.name == "logreg_balanced_alpha_10.0":
            return Pipeline(
                [
                    ("preprocess", build_preprocessor("base")),
                    ("model", LogisticRegression(max_iter=1, solver="lbfgs")),
                ]
            )
        return build_candidate(candidate)

    candidates = default_candidates()
    results, _, _ = run_all(df, folds, candidates, factory)
    failed = [r for r in results if r["candidate"] == "rf_max_depth_8"]
    assert {r["status"] for r in failed} == {"failed"}
    assert all("RuntimeError: boom" in r["failure"] for r in failed)
    unconv = [r for r in results if r["candidate"] == "logreg_balanced_alpha_10.0"]
    assert {r["status"] for r in unconv} == {"not_converged"}
    assert all(r["convergence"]["converged"] is False for r in unconv)
    assert {r["status"] for r in results if r["candidate"] == "rf_max_depth_16"} == {
        "ok"
    }  # the run continued

    rows = candidate_rows(candidates, results, len(folds))
    selection = select_candidate(rows)
    assert {"rf_max_depth_8", "logreg_balanced_alpha_10.0"} <= set(
        selection["ineligible"]
    )
    assert selection["selected"] not in selection["ineligible"]


def test_a_candidate_valid_in_only_two_folds_is_not_eligible():
    rows = [row("a", [0.9, 0.9, 0.9], valid=False), row("b", [0.5, 0.5, 0.5])]
    assert select_candidate(rows)["selected"] == "b"
    with pytest.raises(SelectionError, match="no candidate"):
        select_candidate([row("a", [0.9, 0.9, 0.9], valid=False)])


# --------------------------------------------------------------- selection


def test_selection_by_mean_average_precision_not_by_a_single_fold():
    rows = [
        row("peaky", [0.99, 0.3, 0.3]),  # best single fold, mean 0.5267
        row("steady", [0.6, 0.6, 0.6]),
    ]
    sel = select_candidate(rows)
    assert sel["selected"] == "steady" and sel["decided_by"] == "mean_average_precision"
    assert [r["candidate"] for r in sel["ranking"]] == ["steady", "peaky"]


def test_tie_goes_to_the_simplest_by_the_explicit_rule():
    c = CANDIDATES
    rows = [
        row("rf", [0.7, 0.7, 0.7], complexity=c["rf_max_depth_8"].complexity),
        row(
            "lr_a10",
            [0.7, 0.7, 0.70001],
            complexity=c["logreg_balanced_alpha_10.0"].complexity,
        ),
        row(
            "lr_a01",
            [0.7, 0.7, 0.7],
            complexity=c["logreg_balanced_alpha_0.1"].complexity,
        ),
        row("worse", [0.5, 0.5, 0.5]),
    ]
    sel = select_candidate(rows)
    assert sel["decided_by"] == "tie_break_simplicity"
    assert sel["tied_candidates"][0] == "lr_a10"  # logistic before forest, larger alpha
    assert set(sel["tied_candidates"]) == {"rf", "lr_a10", "lr_a01"}
    assert sel["selected"] == "lr_a10" and "simplest" in sel["tie_rule"]
    assert CANDIDATES["control"].complexity < CANDIDATES[REFERENCE_CANDIDATE].complexity
    assert (
        CANDIDATES[REFERENCE_CANDIDATE].complexity
        < CANDIDATES["random_undersampling"].complexity
        < CANDIDATES["rf_max_depth_8"].complexity
        < CANDIDATES["rf_max_depth_16"].complexity
    )


def test_advantage_is_flagged_as_small_or_dependent_on_one_fold():
    ref = {1: 0.5, 2: 0.5, 3: 0.5}
    small = advantage_over({1: 0.505, 2: 0.506, 3: 0.504}, ref)
    assert small["small_advantage"] and not small["depends_on_one_fold"]
    one = advantage_over({1: 0.8, 2: 0.49, 3: 0.5}, ref)
    assert one["depends_on_one_fold"] and one["folds_better"] == 1
    assert one["mean_delta_without_best_fold"] < 0
    solid = advantage_over({1: 0.6, 2: 0.62, 3: 0.65}, ref)
    assert not solid["small_advantage"] and not solid["depends_on_one_fold"]
    assert advantage_over({1: 0.6, 2: 0.6, 3: 0.6}, None)["available"] is False


# ------------------------------------------------------ scores and rows


def test_scores_correspond_to_their_validation_rows_and_labels(dev):
    df, folds = dev
    candidate = CANDIDATES["logreg_balanced_alpha_0.1"]
    scores = {}
    for fold in folds:
        _, scores[(candidate.name, fold.number)] = run_fold(df, fold, candidate)
    table = oof_table(folds, df["Class"].to_numpy(), scores, candidate.name)
    verify_oof_scores(df, folds, table)
    assert len(table) == sum(len(f.val_idx) for f in folds)
    assert table["row_position"].is_unique
    for fold in folds:
        part = table[table["fold"] == fold.number]
        assert set(part["row_position"]) == set(fold.val_idx.tolist())
        assert (
            part["label"].to_numpy() == df["Class"].to_numpy()[part["row_position"]]
        ).all()

    bad_cases = {
        "duplicate": lambda t: pd.concat([t, t.iloc[[0]]], ignore_index=True),
        "missing": lambda t: t.iloc[1:].reset_index(drop=True),
        "wrong fold": lambda t: t.assign(fold=t["fold"] % 3 + 1),
        "wrong label": lambda t: t.assign(label=1 - t["label"]),
        "nan": lambda t: t.assign(score=np.where(t.index == 0, np.nan, t["score"])),
    }
    for name, tamper in bad_cases.items():
        with pytest.raises(ProtocolError):
            verify_oof_scores(df, folds, tamper(table))
        assert name


# --------------------------------------------------------------------- CLI


def test_cli_end_to_end_selection_scores_reproducibility_and_references(tmp_path):
    _, out = make_dev(tmp_path)
    before = _tree(out)
    stage6 = tmp_path / "s6"
    assert run_cli("imbalance", *_args(out, stage6)).returncode == 0
    ref = ["--reference-report", str(stage6 / "fold_results.json")]

    first = run_cli("training", *_args(out, tmp_path / "r1", *ref))
    assert first.returncode in (0, 3), first.stderr
    folder = tmp_path / "r1"
    assert {p.name for p in folder.iterdir()} == set(OUTPUT_NAMES)

    report = json.loads((folder / "fold_results.json").read_text("utf-8"))
    assert report["reference_check"]["status"] == "verified"
    assert len(report["results"]) == 8 * 3
    assert report["test_integrity"]["matches_manifest"] is True
    grid = json.loads((folder / "candidate_grid.json").read_text("utf-8"))
    assert grid["registered_before_training"] is True and len(grid["candidates"]) == 8

    selected = json.loads((folder / "selected_config.json").read_text("utf-8"))
    summary = json.loads((folder / "summary.json").read_text("utf-8"))
    assert selected["selected_candidate"] == summary["selection"]["selected"]
    assert (
        selected["estimator_parameters"]
        and selected["provenance"]["development"]["sha256"]
    )
    assert selected["oof_scores"]["sha256"] == sha(folder / OOF_CSV)

    df, folds = development_folds(out / "development.csv", out / "split_metadata.json")
    table = load_oof_scores(folder / OOF_CSV, df, folds)
    assert len(table) == selected["oof_scores"]["rows"]
    # the saved scores reproduce the selected candidate's reported Average Precision
    from sklearn.metrics import average_precision_score

    for fold in folds:
        part = table[table["fold"] == fold.number]
        expected = selected["average_precision_by_fold"][str(fold.number)]
        got = average_precision_score(part["label"], part["score"])
        assert got == pytest.approx(expected, abs=1e-9)

    second = run_cli("training", *_args(out, tmp_path / "r2", *ref))
    assert second.returncode == first.returncode
    assert _tree(folder) == _tree(tmp_path / "r2")  # reproducible
    assert _tree(out) == before  # reservation intact


def test_cli_stops_when_a_reference_does_not_reproduce_stage_6(tmp_path):
    _, out = make_dev(tmp_path)
    stage6 = tmp_path / "s6"
    run_cli("imbalance", *_args(out, stage6))
    path = stage6 / "fold_results.json"
    doc = json.loads(path.read_text("utf-8"))
    doc["results"][0]["average_precision"] = 0.123
    path.write_text(json.dumps(doc), encoding="utf-8")
    run = run_cli(
        "training", *_args(out, tmp_path / "r", "--reference-report", str(path))
    )
    assert run.returncode == 1 and "do not reproduce" in run.stderr
    assert not (tmp_path / "r" / "selected_config.json").exists()


def test_grid_is_written_before_any_candidate_is_trained(tmp_path):
    _, out = make_dev(tmp_path)
    rep = tmp_path / "r"
    states = []

    def factory(candidate):
        states.append((rep / "candidate_grid.json").is_file())
        return build_candidate(candidate)

    generate(
        out / "development.csv",
        out / "split_metadata.json",
        rep,
        reference_report=tmp_path / "missing.json",
        factory=factory,
    )
    assert states and all(states)


def test_cli_rejects_test_full_csv_and_modified_development(tmp_path):
    src, out = make_dev(tmp_path)
    for bad in (out / "test.csv", src):
        run = run_cli(
            "training",
            "--input",
            str(bad),
            "--metadata",
            str(out / "split_metadata.json"),
            "--output-dir",
            str(tmp_path / "x"),
        )
        assert run.returncode == 1 and run.stdout == ""
        assert not (tmp_path / "x").exists()
    modified = out / "development.csv"
    modified.write_text(
        modified.read_text("utf-8").replace("0", "1", 1), encoding="utf-8"
    )
    run = run_cli("training", *_args(out, tmp_path / "x"))
    assert run.returncode == 1 and not (tmp_path / "x").exists()


def test_cli_refuses_to_overwrite_its_inputs(tmp_path):
    _, out = make_dev(tmp_path)
    stage6 = tmp_path / "s6"
    run_cli("imbalance", *_args(out, stage6))
    clash = run_cli(
        "training",
        *_args(out, stage6, "--reference-report", str(stage6 / "fold_results.json")),
    )
    assert clash.returncode == 1
