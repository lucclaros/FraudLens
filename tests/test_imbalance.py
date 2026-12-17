import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression

from fraudlens import imbalance
from fraudlens.baselines import LOGREG_PARAMS, MODEL_SPECS, evaluate_scores
from fraudlens.baselines import run_fold as baseline_run_fold
from fraudlens.imbalance import (
    CONTROL,
    SEED,
    STRATEGIES,
    build_strategy,
    run_all,
    run_fold,
    summarize,
    undersampling_applicable,
)
from fraudlens.preprocessing import build_preprocessor
from fraudlens.reserve import reserve_test
from fraudlens.validation import development_folds, training_match_mask
from tests.conftest import synthetic_rows, write_dataset

ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signal_rows(n=500, fraud_every=20):
    rows = synthetic_rows(range(n), fraud_every=fraud_every)
    for row in rows:
        if row["Class"] == "1":
            row["V1"] = f"{float(row['V1']) + 8:.6f}"
    return rows


def make_dev(tmp_path, rows=None):
    src = write_dataset(tmp_path / "all.csv", rows or signal_rows())
    out = tmp_path / "splits"
    reserve_test(src, out)
    return src, out


@pytest.fixture
def dev(tmp_path):
    _, out = make_dev(tmp_path)
    return development_folds(out / "development.csv", out / "split_metadata.json")


def _tree(folder):
    return {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }


# ----------------------------------------------------- strategy definitions


def test_strategies_differ_only_in_the_intended_setting():
    control = build_strategy(CONTROL).named_steps["model"].get_params()
    balanced = build_strategy("class_weight_balanced").named_steps["model"].get_params()
    assert control["class_weight"] is None and balanced["class_weight"] == "balanced"
    assert {k: v for k, v in control.items() if k != "class_weight"} == {
        k: v for k, v in balanced.items() if k != "class_weight"
    }
    under = build_strategy("random_undersampling")
    assert under.named_steps["model"].get_params() == control  # estimator untouched
    sampler = under.named_steps["sampler"]
    assert sampler.random_state == SEED and sampler.sampling_strategy == pytest.approx(
        0.1
    )


def test_control_reproduces_the_stage_5_logreg_base(dev):
    df, folds = dev
    for fold in folds:
        control = run_fold(df, fold, CONTROL)["entry"]
        base, _, _ = baseline_run_fold(df, fold, MODEL_SPECS[1])
        for key in (
            "average_precision",
            "roc_auc",
            "pr_auc_trapezoid",
            "precision",
            "recall",
            "f1",
            "confusion",
            "prevalence",
            "predicted_positive",
        ):
            assert control[key] == base[key], key
        assert control["convergence"]["n_iter"] == base["convergence"]["n_iter"]


def test_balanced_weights_are_computed_from_the_training_rows(dev):
    df, folds = dev
    for fold in folds:
        entry = run_fold(df, fold, "class_weight_balanced")["entry"]
        n = len(fold.train_idx)
        pos = int(df["Class"].iloc[fold.train_idx].sum())
        assert entry["class_weights"]["0"] == pytest.approx(
            n / (2 * (n - pos)), abs=1e-9
        )
        assert entry["class_weights"]["1"] == pytest.approx(n / (2 * pos), abs=1e-9)
        assert entry["training_after"] == entry["training_before"]  # no resampling


# --------------------------------------------- undersampling gets training only


CALLS: list = []


class RecordingSampler(RandomUnderSampler):
    def fit_resample(self, X, y, **params):
        CALLS.append((len(X), int(np.sum(y)), len(y)))
        return super().fit_resample(X, y, **params)


def test_undersampler_receives_only_original_training_rows_and_keeps_positives(dev):
    df, folds = dev
    fitted = []

    def factory(strategy):
        model = ImbPipeline(
            [
                *build_preprocessor("base").steps,
                ("sampler", RecordingSampler(sampling_strategy=0.1, random_state=SEED)),
                ("model", LogisticRegression(**LOGREG_PARAMS)),
            ]
        )
        fitted.append(model)
        return model

    for fold in folds:
        CALLS.clear()
        run = run_fold(df, fold, "random_undersampling", factory)
        entry, model = run["entry"], fitted[-1]
        y_train = df["Class"].iloc[fold.train_idx].to_numpy()
        n_train, pos = len(fold.train_idx), int(y_train.sum())
        assert CALLS == [(n_train, pos, n_train)]  # not validation rows
        scaler = model.named_steps["columns"].transformers_[0][1]
        assert (
            scaler.n_samples_seen_ == n_train
        )  # preprocessor saw the original training
        kept = model.named_steps["sampler"].sample_indices_
        assert kept.max() < n_train and len(set(kept.tolist())) == len(kept)
        assert entry["training_after"]["class_1"] == pos  # every positive kept
        assert entry["training_after"]["class_0"] == 10 * pos
        assert set(np.flatnonzero(y_train == 1)) <= set(kept.tolist())
        assert entry["training_after"]["rows"] == 11 * pos < n_train
        assert entry["training_reduction_percent"] == pytest.approx(
            100 * (1 - 11 * pos / n_train), abs=1e-8
        )


def test_undersampling_is_reproducible_with_the_fixed_seed(dev):
    df, folds = dev
    a = run_fold(df, folds[0], "random_undersampling")
    b = run_fold(df, folds[0], "random_undersampling")
    assert np.array_equal(a["scores"], b["scores"]) and a["entry"] == b["entry"]

    def other_seed(strategy):
        pipe = build_strategy(strategy)
        pipe.named_steps["sampler"].set_params(random_state=SEED + 1)
        return pipe

    c = run_fold(df, folds[0], "random_undersampling", other_seed)
    assert not np.array_equal(a["scores"], c["scores"])  # the seed is what fixes it


def test_target_not_applicable_is_reported_with_the_reason():
    assert undersampling_applicable(5, 50) is None
    assert undersampling_applicable(5, 49).reason.startswith(
        "only 49 Class 0 rows for 5"
    )
    assert undersampling_applicable(0, 10) is not None


def test_not_applicable_fold_gets_no_result_but_a_reason(tmp_path):
    _, out = make_dev(tmp_path, signal_rows(fraud_every=3))  # 1 Class 1 per 2 Class 0
    df, folds = development_folds(out / "development.csv", out / "split_metadata.json")
    run = run_fold(df, folds[0], "random_undersampling")
    assert run["entry"]["applicable"] is False and run["scores"] is None
    assert "1:10 target needs at least" in run["entry"]["not_applicable_reason"]
    results, _ = run_all(df, folds)
    summary = summarize(results)
    assert summary["strategies"]["random_undersampling"]["folds"] == []
    assert summary["strategies"][CONTROL]["folds"] == [1, 2, 3]


# ---------------------------------------------- validation and the shared mask


def test_validation_rows_and_prevalence_are_identical_for_every_strategy(dev):
    df, folds = dev
    for fold in folds:
        runs = [run_fold(df, fold, s) for s in STRATEGIES]
        y_val = df["Class"].iloc[fold.val_idx].to_numpy()
        for run in runs:
            assert np.array_equal(run["y_val"], y_val)
            assert len(run["scores"]) == len(fold.val_idx)
            assert run["entry"]["validation"]["rows"] == len(fold.val_idx)
            assert run["entry"]["validation"]["prevalence"] == pytest.approx(
                y_val.mean()
            )
        assert len({r["entry"]["prevalence"] for r in runs}) == 1


def test_sensitivity_mask_is_shared_and_matches_the_definition(tmp_path):
    rows = signal_rows()
    # validation rows (fold 1 validation is rows 160-239) repeating training records
    rows[200] = {**rows[3], "Time": "200", "Class": "0"}
    rows[201] = {**rows[7], "Time": "201"}
    _, out = make_dev(tmp_path, rows)
    df, folds = development_folds(out / "development.csv", out / "split_metadata.json")
    fold = folds[0]
    expected = training_match_mask(df, fold)
    assert expected.sum() >= 2
    flagged = df.index[fold.val_idx][expected]
    assert {200, 201} <= set(flagged.tolist())
    runs = [run_fold(df, fold, s) for s in STRATEGIES]
    assert all(np.array_equal(r["mask"], expected) for r in runs)
    assert len({r["entry"]["sensitivity"]["mask_sha256"] for r in runs}) == 1
    for r in runs:
        sens, y = r["entry"]["sensitivity"], r["y_val"]
        keep = ~expected
        assert sens["excluded_rows"] == int(expected.sum())
        assert sens["kept_rows"] == int(keep.sum())
        assert sens["excluding_training_matches"] == imbalance._with_fp_fn(
            evaluate_scores(y[keep], r["scores"][keep])
        )
        assert sens["full"]["average_precision"] == r["entry"]["average_precision"]


def test_sensitivity_metrics_can_be_undefined_and_are_reported_as_null(tmp_path):
    rows = signal_rows()
    # every fold-1 validation positive repeats a training positive
    for i in range(160, 240, 20):
        rows[i] = {**rows[0], "Time": str(i), "Class": "1"}
    _, out = make_dev(tmp_path, rows)
    report, summary = imbalance.generate(
        out / "development.csv", out / "split_metadata.json", tmp_path / "rep"
    )
    first = next(
        r for r in report["results"] if r["strategy"] == CONTROL and r["fold"] == 1
    )
    kept = first["sensitivity"]["excluding_training_matches"]
    assert first["sensitivity"]["kept_class_1"] == 0
    assert kept["average_precision"] is None and kept["recall"] is None
    assert first["average_precision"] is not None  # all validation rows still defined
    text = (tmp_path / "rep" / "fold_results.json").read_text("utf-8")
    json.loads(text, parse_constant=lambda t: (_ for _ in ()).throw(AssertionError(t)))
    assert "n/a" in (tmp_path / "rep" / "summary.md").read_text("utf-8") or summary


def test_summary_deltas_and_counts():
    def row(strategy, fold, ap, kept_ap):
        base = {
            "strategy": strategy,
            "fold": fold,
            "applicable": True,
            "roc_auc": 0.9,
            "predicted_positive": 10,
            "fp": 1,
            "fn": 2,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "average_precision": ap,
            "ap_over_prevalence": 1.0,
            "pr_auc_trapezoid": 0.5,
        }
        base["sensitivity"] = {
            "full": {"average_precision": ap},
            "excluding_training_matches": {"average_precision": kept_ap},
        }
        return base

    results = [row(CONTROL, k, a, a) for k, a in [(1, 0.5), (2, 0.6), (3, 0.7)]]
    results += [
        row("class_weight_balanced", k, a, a) for k, a in [(1, 0.6), (2, 0.5), (3, 0.9)]
    ]
    c = summarize(results)["comparison_with_control"]["class_weight_balanced"]
    assert c["average_precision_delta_by_fold"] == {1: 0.1, 2: -0.1, 3: 0.2}
    assert c["folds_better_than_control"] == 2 and c["folds_worse_than_control"] == 1


# ---------------------------------------------------------------------- CLI


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraudlens.imbalance", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def _args(out, rep):
    return [
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
        "--output-dir",
        str(rep),
    ]


def test_cli_ok_reproducible_control_matches_baselines_and_reserve_intact(tmp_path):
    _, out = make_dev(tmp_path)
    before = _tree(out)
    ok = run_cli(*_args(out, tmp_path / "r1"))
    assert ok.returncode == 0 and ok.stderr == "", ok.stderr
    report = json.loads((tmp_path / "r1" / "fold_results.json").read_text("utf-8"))
    assert {(r["strategy"], r["fold"]) for r in report["results"]} == {
        (s, k) for s in STRATEGIES for k in (1, 2, 3)
    }
    assert set(report["test_integrity"]) == {"sha256", "matches_manifest"}
    for name in ("fold_results.csv", "summary.json", "summary.md"):
        assert (tmp_path / "r1" / name).stat().st_size > 0
    png = (tmp_path / "r1" / "plots" / "pr_curves.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    run_cli(*_args(out, tmp_path / "r2"))
    assert _tree(tmp_path / "r1") == _tree(tmp_path / "r2")  # reproducible
    assert _tree(out) == before  # reservation intact

    base = subprocess.run(
        [sys.executable, "-m", "fraudlens.baselines", *_args(out, tmp_path / "b")],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert base.returncode == 0, base.stderr
    base_rows = {
        r["fold"]: r
        for r in json.loads((tmp_path / "b" / "fold_results.json").read_text("utf-8"))[
            "results"
        ]
        if r["model"] == "logreg_base"
    }
    for r in report["results"]:
        if r["strategy"] == CONTROL:
            assert r["average_precision"] == base_rows[r["fold"]]["average_precision"]
            assert r["confusion"] == base_rows[r["fold"]]["confusion"]


def test_cli_empty_sensitivity_subset_keeps_full_results_and_reports_null(tmp_path):
    rows = signal_rows(n=500, fraud_every=20)
    for row in rows:  # distinct Time, identical Amount and V1..V28 everywhere
        row.update({"Amount": "10.00", **{f"V{k}": "0.500000" for k in range(1, 29)}})
    _, out = make_dev(tmp_path, rows)
    run = run_cli(*_args(out, tmp_path / "r"))
    assert run.returncode == 0 and run.stderr == "", run.stderr

    report = json.loads((tmp_path / "r" / "fold_results.json").read_text("utf-8"))
    assert len(report["results"]) == 9
    for r in report["results"]:
        assert r["applicable"]  # 1:10 undersampling is applicable in every fold
        assert r["average_precision"] is not None  # full evaluation is kept
        assert r["validation"]["class_1"] > 0 and r["validation"]["class_0"] > 0
        assert r["training_before"]["class_1"] > 0
        sens = r["sensitivity"]
        assert sens["kept_rows"] == 0 and sens["kept_class_1"] == 0
        assert sens["excluded_rows"] == r["validation"]["rows"]
        assert "0 validation rows remain" in sens["excluding_training_matches_note"]
        empty = sens["excluding_training_matches"]
        assert empty["validation_rows"] == 0
        for key in ("average_precision", "pr_auc_trapezoid", "roc_auc", "precision"):
            assert empty[key] is None
        assert sens["full"]["average_precision"] == r["average_precision"]
    for info in report["sensitivity_masks"].values():
        assert info["kept_rows"] == 0 and "0 validation rows" in info["note"]

    summary = json.loads((tmp_path / "r" / "summary.json").read_text("utf-8"))
    for s in summary["strategies"].values():
        spread = s["sensitivity_average_precision"]["excluding_training_matches"]
        assert spread["mean"] is None and spread["n_folds_defined"] == 0
        assert s["sensitivity_average_precision"]["all_validation_rows"]["mean"]
    for c in summary["comparison_with_control"].values():
        assert c["average_precision_delta_by_fold_excluding_training_matches"] == {}
    assert "0 validation rows remain" in (tmp_path / "r" / "summary.md").read_text(
        "utf-8"
    )


def test_cli_rejects_test_full_csv_and_modified_development(tmp_path):
    src, out = make_dev(tmp_path)
    rep = tmp_path / "rep"
    for bad in (out / "test.csv", src):
        proc = run_cli(
            "--input",
            str(bad),
            "--metadata",
            str(out / "split_metadata.json"),
            "--output-dir",
            str(rep),
        )
        assert proc.returncode == 1 and proc.stdout == ""
        assert proc.stderr.startswith("FAILED:")
    with (out / "development.csv").open("a", encoding="utf-8") as handle:
        handle.write(",".join(["0"] * 31) + "\n")
    proc = run_cli(*_args(out, rep))
    assert proc.returncode == 1 and "SHA-256" in proc.stderr
    assert not rep.exists()


def test_cli_refuses_to_overwrite_inputs_and_checks_class_coverage(tmp_path):
    _, out = make_dev(tmp_path)
    meta = (out / "split_metadata.json").rename(out / "summary.json")
    before = _tree(out)
    proc = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(meta),
        "--output-dir",
        str(out),
    )
    assert proc.returncode == 1 and "is the manifest" in proc.stderr
    assert _tree(out) == before

    bad_rows = signal_rows()
    for i, row in enumerate(bad_rows):
        row["Class"] = "1" if i < 30 else "0"
    bad = tmp_path / "bad"
    bad.mkdir()
    _, bad_out = make_dev(bad, bad_rows)
    proc = run_cli(*_args(bad_out, tmp_path / "rep"))
    assert proc.returncode == 1 and "has no Class 1 rows" in proc.stderr
    assert "Traceback" not in proc.stderr and not (tmp_path / "rep").exists()


def test_cli_exit_3_when_the_undersampling_target_is_not_applicable(tmp_path):
    _, out = make_dev(tmp_path, signal_rows(fraud_every=3))
    proc = run_cli(*_args(out, tmp_path / "rep"))
    assert proc.returncode == 3
    assert "WARNING: random_undersampling fold 1: not applicable" in proc.stderr
    assert "Traceback" not in proc.stderr
    report = json.loads((tmp_path / "rep" / "fold_results.json").read_text("utf-8"))
    assert report["attention"] and (tmp_path / "rep" / "summary.md").is_file()
