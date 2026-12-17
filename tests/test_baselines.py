import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from fraudlens import baselines
from fraudlens.baselines import (
    LOGREG_PARAMS,
    MODEL_SPECS,
    ModelSpec,
    build_model,
    evaluate_scores,
    non_converged,
    run_all,
    run_fold,
    summarize,
)
from fraudlens.preprocessing import split_features_target
from fraudlens.reserve import reserve_test
from fraudlens.validation import development_folds
from tests.conftest import synthetic_rows, write_dataset

ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signal_rows(n=250):
    """Synthetic rows where Class 1 has a shifted V1, so a model can learn it."""
    rows = synthetic_rows(range(n), fraud_every=5)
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
    _src, out = make_dev(tmp_path)
    df, folds = development_folds(out / "development.csv", out / "split_metadata.json")
    return df, folds


# ------------------------------------------------------ metrics, known results


def test_known_small_case():
    m = evaluate_scores([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert m["prevalence"] == 0.5
    assert m["average_precision"] == pytest.approx(5 / 6)  # 0.5*1 + 0.5*(2/3)
    assert m["pr_auc_trapezoid"] == pytest.approx(19 / 24)  # trapezoid differs from AP
    assert m["pr_auc_trapezoid"] != pytest.approx(m["average_precision"])
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["confusion"] == {"tn": 2, "fp": 0, "fn": 1, "tp": 1}
    assert (m["precision"], m["recall"]) == (1.0, 0.5)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["predicted_positive"] == 1


def test_perfect_and_inverted_ranking():
    perfect = evaluate_scores([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert perfect["average_precision"] == 1.0 and perfect["roc_auc"] == 1.0
    inverted = evaluate_scores([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert inverted["roc_auc"] == 0.0


def test_constant_scores_below_threshold():
    y = [0, 0, 0, 1]
    m = evaluate_scores(y, [0.3] * 4)
    assert m["average_precision"] == pytest.approx(0.25)  # equals the prevalence
    assert m["ap_over_prevalence"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(0.5)
    assert m["pr_auc_trapezoid"] == pytest.approx(
        (1 + 0.25) / 2
    )  # optimistic trapezoid
    assert m["predicted_positive"] == 0
    assert m["precision"] is None  # undefined, not zero
    assert m["recall"] == 0.0 and m["f1"] == 0.0
    assert m["confusion"] == {"tn": 3, "fp": 0, "fn": 1, "tp": 0}


def test_constant_scores_above_threshold_predict_everything():
    m = evaluate_scores([0, 0, 0, 1], [0.9] * 4)
    assert m["confusion"] == {"tn": 0, "fp": 3, "fn": 0, "tp": 1}
    assert m["precision"] == pytest.approx(0.25) and m["recall"] == 1.0
    assert m["f1"] == pytest.approx(2 / 5)


def test_threshold_is_inclusive_at_half():
    m = evaluate_scores([0, 1], [0.5, 0.5])
    assert m["confusion"] == {"tn": 0, "fp": 1, "fn": 0, "tp": 1}


def test_validation_without_positives_gives_null_not_errors():
    m = evaluate_scores([0, 0, 0], [0.1, 0.2, 0.3])
    assert m["average_precision"] is None and m["roc_auc"] is None
    assert m["pr_auc_trapezoid"] is None and m["recall"] is None
    assert m["precision"] is None and m["f1"] is None
    single = evaluate_scores([1, 1], [0.9, 0.1])
    assert single["roc_auc"] is None and single["average_precision"] is not None


def test_invalid_scores_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        evaluate_scores([0, 1], [0.1, np.nan])
    with pytest.raises(ValueError, match="equal length"):
        evaluate_scores([0, 1], [0.1])


# ------------------------------------------------------- estimator definition


def test_logistic_configuration_is_fixed_without_weights_or_resampling():
    model = build_model(MODEL_SPECS[1]).named_steps["model"]
    params = model.get_params()
    assert params["solver"] == "lbfgs" and params["max_iter"] == 1000
    assert params["class_weight"] is None and params["alpha"] == 1.0
    assert params["l1_ratio"] == 0.0
    assert LOGREG_PARAMS["class_weight"] is None
    dummy = build_model(MODEL_SPECS[0])
    assert isinstance(dummy, DummyClassifier) and dummy.strategy == "prior"


def test_alpha_is_the_inverse_of_the_deprecated_c():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + rng.normal(size=300) > 0.5).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_c = LogisticRegression(C=2.0, solver="lbfgs", max_iter=1000).fit(X, y)
    by_alpha = LogisticRegression(
        alpha=0.5, l1_ratio=0.0, solver="lbfgs", max_iter=1000
    ).fit(X, y)
    assert np.allclose(by_c.coef_, by_alpha.coef_, atol=1e-4)


# ------------------------------------------------------------ fits use training only


FITS: list = []
TRANSFORMS: list = []


class Recorder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        FITS.append((set(X.index), list(X.columns), set(y.index)))
        return self

    def transform(self, X):
        TRANSFORMS.append((set(X.index), list(X.columns)))
        return X


def test_each_fit_uses_only_training_rows_and_never_class(dev):
    df, folds = dev
    for fold in folds:
        FITS.clear()
        TRANSFORMS.clear()

        def factory(spec):
            return Pipeline(
                [("rec", Recorder()), ("clf", DummyClassifier(strategy="prior"))]
            )

        run_fold(df, fold, ModelSpec("spy", "dummy", None), factory)
        train_index = set(df.index[fold.train_idx])
        val_index = set(df.index[fold.val_idx])
        assert len(FITS) == 1
        fit_index, columns, y_index = FITS[0]
        assert fit_index == train_index == y_index
        assert "Class" not in columns and len(columns) == 30
        assert not fit_index & val_index
        assert all(idx == val_index for idx, _ in TRANSFORMS[-1:])
        assert all("Class" not in cols for _, cols in TRANSFORMS)


def test_real_pipelines_learn_from_training_rows_only(dev):
    df, folds = dev
    for fold in folds:
        X_train, y_train = split_features_target(df.iloc[fold.train_idx])
        model = build_model(MODEL_SPECS[1]).fit(X_train, y_train)
        scaler = (
            model.named_steps["preprocess"].named_steps["columns"].transformers_[0][1]
        )
        assert scaler.n_samples_seen_ == len(fold.train_idx)
        assert scaler.mean_[0] == pytest.approx(X_train["Time"].mean())
        names = model.named_steps["preprocess"].get_feature_names_out()
        assert "Class" not in names and model.named_steps["model"].n_features_in_ == 30
        dummy = build_model(MODEL_SPECS[0]).fit(X_train, y_train)
        assert dummy.class_prior_[1] == pytest.approx(y_train.mean())


def test_dummy_scores_are_the_training_prior(dev):
    df, folds = dev
    for fold in folds:
        result, _y_val, scores = run_fold(df, fold, MODEL_SPECS[0])
        assert np.allclose(scores, result["train_prevalence"], atol=1e-9)
        assert result["average_precision"] == pytest.approx(
            result["prevalence"], abs=1e-9
        )
        assert result["roc_auc"] == pytest.approx(0.5)
        assert result["predicted_positive"] == 0 and result["precision"] is None


def test_logistic_regression_learns_the_planted_signal(dev):
    df, folds = dev
    results, _ = run_all(df, folds)
    assert len(results) == 12  # four models on three folds
    for r in results:
        if r["model"].startswith("logreg"):
            assert r["average_precision"] > r["prevalence"] + 0.4 and r["roc_auc"] > 0.9
            assert r["convergence"]["converged"]
    assert non_converged(results) == []


def test_non_convergence_names_fold_and_configuration(dev):
    df, folds = dev

    def tiny(spec):
        return Pipeline(
            [
                ("preprocess", baselines.build_preprocessor(spec.preprocessing)),
                ("model", LogisticRegression(**{**LOGREG_PARAMS, "max_iter": 1})),
            ]
        )

    result, _, _ = run_fold(df, folds[1], MODEL_SPECS[2], tiny)
    assert result["convergence"]["converged"] is False
    assert non_converged([result]) == [
        {"model": "logreg_no_time", "fold": 2, "preprocessing": "no_time", "n_iter": 1}
    ]


# ------------------------------------------------------------------ summary


def test_summary_mean_std_and_deltas():
    def row(model, fold, ap, precision):
        return {
            "model": model,
            "fold": fold,
            "average_precision": ap,
            "precision": precision,
            "prevalence": 0.1,
            "ap_over_prevalence": 1.0,
            "pr_auc_trapezoid": 0.5,
            "roc_auc": 0.5,
            "recall": 0.0,
            "f1": 0.0,
            "predicted_positive": 0,
            "confusion": {"tn": 1, "fp": 0, "fn": 0, "tp": 0},
            "convergence": {"converged": True},
        }

    results = [
        row("logreg_base", k, ap, p)
        for k, ap, p in [(1, 0.5, None), (2, 0.6, 0.4), (3, 0.7, 0.6)]
    ]
    results += [
        row("logreg_no_time", k, ap, None) for k, ap in [(1, 0.6), (2, 0.5), (3, 0.9)]
    ]
    s = summarize(results)
    ap = s["models"]["logreg_base"]["metrics"]["average_precision"]
    assert ap["mean"] == pytest.approx(0.6) and ap["std"] == pytest.approx(0.1)
    precision = s["models"]["logreg_base"]["metrics"]["precision"]
    assert precision["n_folds_defined"] == 2 and precision["mean"] == pytest.approx(0.5)
    cmp = s["comparison_with_base"]["logreg_no_time"]
    assert cmp["average_precision_delta_by_fold"] == {1: 0.1, 2: -0.1, 3: 0.2}
    assert (
        cmp["folds_better_than_reference"] == 2
        and cmp["folds_worse_than_reference"] == 1
    )


# ---------------------------------------------------------------------- CLI


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraudlens.baselines", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def _tree(folder):
    return {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file()
    }


def test_cli_ok_reproducible_and_reserve_intact(tmp_path):
    _src, out = make_dev(tmp_path)
    args = [
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
    ]
    before = _tree(out)
    ok = run_cli(*args, "--output-dir", str(tmp_path / "r1"))
    assert ok.returncode == 0 and ok.stderr == "", ok.stderr
    assert "OK: every model has results on the three folds" in ok.stdout
    report = json.loads((tmp_path / "r1" / "fold_results.json").read_text("utf-8"))
    assert report["development"]["sha256"] == sha(out / "development.csv")
    assert set(report["test_integrity"]) == {"sha256", "matches_manifest"}
    assert {(r["model"], r["fold"]) for r in report["results"]} == {
        (m.name, k) for m in MODEL_SPECS for k in (1, 2, 3)
    }
    assert set(report["models"]) == {m.name for m in MODEL_SPECS}
    for name in ("fold_results.csv", "summary.json", "summary.md"):
        assert (tmp_path / "r1" / name).stat().st_size > 0
    assert (tmp_path / "r1" / "plots" / "pr_curves.png").read_bytes()[
        :8
    ] == b"\x89PNG\r\n\x1a\n"
    summary = json.loads((tmp_path / "r1" / "summary.json").read_text("utf-8"))
    assert set(summary["comparison_with_base"]) == {
        "logreg_no_time",
        "logreg_log_amount",
    }

    run_cli(*args, "--output-dir", str(tmp_path / "r2"))
    assert _tree(tmp_path / "r1") == _tree(
        tmp_path / "r2"
    )  # reproducible, incl. the plot
    assert _tree(out) == before  # reservation intact


def test_cli_rejects_test_full_csv_and_modified_development(tmp_path):
    src, out = make_dev(tmp_path)
    meta = str(out / "split_metadata.json")
    rep = tmp_path / "rep"
    for bad in (out / "test.csv", src):
        proc = run_cli(
            "--input", str(bad), "--metadata", meta, "--output-dir", str(rep)
        )
        assert proc.returncode == 1 and proc.stdout == ""
        assert proc.stderr.startswith("FAILED:")
    with (out / "development.csv").open("a", encoding="utf-8") as handle:
        handle.write(",".join(["0"] * 31) + "\n")
    proc = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        meta,
        "--output-dir",
        str(rep),
    )
    assert proc.returncode == 1 and "SHA-256" in proc.stderr
    assert not rep.exists()


def test_cli_refuses_to_overwrite_its_inputs(tmp_path):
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


def test_cli_reports_non_convergence_with_exit_code_3(tmp_path, monkeypatch, capsys):
    _, out = make_dev(tmp_path)
    monkeypatch.setitem(LOGREG_PARAMS, "max_iter", 1)
    code = baselines.main(
        [
            "--input",
            str(out / "development.csv"),
            "--metadata",
            str(out / "split_metadata.json"),
            "--output-dir",
            str(tmp_path / "rep"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 3
    assert "WARNING: logreg_base did not converge on fold 1" in captured.err
    assert (tmp_path / "rep" / "fold_results.json").is_file()
    report = json.loads((tmp_path / "rep" / "fold_results.json").read_text("utf-8"))
    assert report["non_converged"]


def test_cli_negative_amounts_fail_cleanly_for_log_amount(tmp_path):
    rows = signal_rows()
    rows[170]["Amount"] = "-3"
    _, out = make_dev(tmp_path, rows)
    proc = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
        "--output-dir",
        str(tmp_path / "rep"),
    )
    assert proc.returncode == 1 and proc.stdout == ""
    assert "logreg_log_amount" in proc.stderr and "negative" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not (tmp_path / "rep").exists()


# ------------------------------------------------- audit regressions (Stage 5)


@pytest.mark.parametrize(
    "labels",
    [
        [0.25, 1.75],
        [0, 2],
        [-1, 1],
        [0, 0.5],
        [0, np.nan],
        [0, np.inf],
        ["a", "b"],
        [0, None],
    ],
)
def test_labels_other_than_binary_are_rejected(labels):
    with pytest.raises(ValueError, match="y_true"):
        evaluate_scores(labels, [0.1, 0.9])


def test_fractional_labels_no_longer_give_a_perfect_average_precision():
    with pytest.raises(ValueError, match="only the labels 0 and 1"):
        evaluate_scores([0.25, 1.75], [0.1, 0.9])  # used to report AP = 1.0


def test_binary_labels_of_any_numeric_type_are_accepted():
    expected = evaluate_scores([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    for labels in (
        [0.0, 0.0, 1.0, 1.0],
        [False, False, True, True],
        np.array([0, 0, 1, 1], dtype=np.int8),
        pd.Series([0, 0, 1, 1]),
    ):
        assert evaluate_scores(labels, [0.1, 0.4, 0.35, 0.8]) == expected


def test_single_class_direct_calls_keep_their_documented_nulls():
    only_negative = evaluate_scores([0, 0], [0.2, 0.3])
    assert (
        only_negative["average_precision"] is None and only_negative["roc_auc"] is None
    )
    only_positive = evaluate_scores([1, 1], [0.9, 0.1])
    assert (
        only_positive["roc_auc"] is None
        and only_positive["average_precision"] is not None
    )


def test_roc_auc_counts_a_tie_as_half():
    assert evaluate_scores([0, 1], [0.5, 0.5])["roc_auc"] == pytest.approx(0.5)
    # pairs: (pos 0.5, neg 0.5) tie -> 0.5; (pos 0.9, neg 0.5) -> 1; mean 0.75
    assert evaluate_scores([0, 1, 1], [0.5, 0.5, 0.9])["roc_auc"] == pytest.approx(0.75)
    assert "half" in baselines.METRIC_DEFINITIONS["roc_auc"]


def _failing_dataset(tmp_path, name, class_of):
    base = tmp_path / name
    base.mkdir()
    rows = signal_rows()
    for i, row in enumerate(rows):
        row["Class"] = class_of(i)
    return make_dev(base, rows)[1]


def _cli_args(out, rep):
    return [
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
        "--output-dir",
        str(rep),
    ]


def test_cli_fails_cleanly_when_a_validation_window_has_no_positives(tmp_path):
    out = _failing_dataset(tmp_path, "bad", lambda i: "1" if i < 30 else "0")
    rep = tmp_path / "rep"
    proc = run_cli(*_cli_args(out, rep))
    assert proc.returncode == 1 and proc.stdout == ""
    assert proc.stderr.startswith("FAILED:") and "Traceback" not in proc.stderr
    assert "fold 1 validation window has no Class 1 rows" in proc.stderr
    assert not rep.exists()  # no partial output


def test_cli_fails_cleanly_when_training_contains_only_class_1(tmp_path):
    out = _failing_dataset(tmp_path, "bad", lambda i: "1" if i < 80 else "0")
    rep = tmp_path / "rep"
    proc = run_cli(*_cli_args(out, rep))
    assert proc.returncode == 1 and proc.stdout == ""
    assert "Traceback" not in proc.stderr
    assert "fold 1 training window has no Class 0 rows" in proc.stderr
    assert not rep.exists()


def test_failed_coverage_check_keeps_previous_reports(tmp_path):
    _, good = make_dev(tmp_path)
    rep = tmp_path / "rep"
    assert run_cli(*_cli_args(good, rep)).returncode == 0
    before = _tree(rep)
    bad = _failing_dataset(tmp_path, "bad", lambda i: "1" if i < 30 else "0")
    proc = run_cli(*_cli_args(bad, rep))
    assert proc.returncode == 1 and "has no Class" in proc.stderr
    assert _tree(rep) == before


def test_coverage_names_every_problem(dev):
    df, folds = dev
    broken = df.copy()
    broken["Class"] = 0
    with pytest.raises(baselines.BaselineError) as caught:
        baselines.check_class_coverage(broken, folds)
    message = str(caught.value)
    assert "fold 1 training window has no Class 1 rows" in message
    assert "fold 3 validation window has no Class 1 rows" in message
    baselines.check_class_coverage(df, folds)  # a valid dataset passes
