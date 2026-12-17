import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from fraudlens.preprocessing import (
    CONFIGS,
    INPUT_COLUMNS,
    V_COLUMNS,
    build_preprocessor,
    check_fold,
    split_features_target,
)
from fraudlens.reserve import reserve_test
from fraudlens.validation import development_folds
from tests.conftest import synthetic_rows, write_dataset

ROOT = Path(__file__).resolve().parent.parent
BASE_NAMES = ["Time", "Amount", *V_COLUMNS]


def frame(n=60, seed=0, **overrides):
    df = pd.DataFrame(synthetic_rows(range(n), seed=seed, fraud_every=5)).astype(float)
    for column, value in overrides.items():
        df[column] = value
    return df


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------- columns and names


def test_output_names_are_deterministic_per_config():
    X, _ = split_features_target(frame())
    expected = {
        "base": BASE_NAMES,
        "no_time": ["Amount", *V_COLUMNS],
        "log_amount": ["Time", "Amount_log1p", *V_COLUMNS],
    }
    for name, names in expected.items():
        pre = build_preprocessor(name).fit(X)
        assert pre.get_feature_names_out().tolist() == names
        assert pre.transform(X).shape == (len(X), len(names))


def test_input_column_order_does_not_matter():
    X, _ = split_features_target(frame())
    shuffled = X[list(reversed(X.columns))]
    a = build_preprocessor().fit_transform(X)
    b = build_preprocessor().fit_transform(shuffled)
    assert np.array_equal(a, b)


def test_class_is_excluded_from_inputs():
    df = frame()
    X, y = split_features_target(df)
    assert "Class" not in X.columns and list(X.columns) == INPUT_COLUMNS
    assert y.name == "Class"
    names = build_preprocessor().fit(X).get_feature_names_out()
    assert "Class" not in names
    with pytest.raises(ValueError, match="'Class' must not be an input"):
        build_preprocessor().fit(df)


def test_unexpected_missing_and_non_finite_inputs_are_rejected():
    X, _ = split_features_target(frame())
    with pytest.raises(ValueError, match="unexpected columns: \\['Extra'\\]"):
        build_preprocessor().fit(X.assign(Extra=1.0))
    with pytest.raises(ValueError, match="missing columns: \\['V3'\\]"):
        build_preprocessor().fit(X.drop(columns="V3"))
    with pytest.raises(ValueError, match="NaN or infinite"):
        build_preprocessor().fit(X.assign(V1=np.nan))
    with pytest.raises(TypeError):
        build_preprocessor().fit(X.to_numpy())


# --------------------------------------------------------- transformations


def test_base_standardizes_time_and_amount_and_keeps_v_unchanged():
    X, _ = split_features_target(frame(200))
    out = pd.DataFrame(build_preprocessor().fit_transform(X), columns=BASE_NAMES)
    for column in ("Time", "Amount"):
        assert out[column].mean() == pytest.approx(0, abs=1e-9)
        assert out[column].std(ddof=0) == pytest.approx(1)
    assert np.array_equal(out[V_COLUMNS].to_numpy(), X[V_COLUMNS].to_numpy())


def test_no_time_variant_changes_only_time():
    X, _ = split_features_target(frame())
    base = pd.DataFrame(build_preprocessor("base").fit_transform(X), columns=BASE_NAMES)
    no_time = build_preprocessor("no_time").fit_transform(X)
    assert np.array_equal(no_time, base.drop(columns="Time").to_numpy())


def test_log_amount_variant_changes_only_amount_and_admits_zero():
    X, _ = split_features_target(frame(100))
    X.loc[X.index[:3], "Amount"] = 0.0
    out = build_preprocessor("log_amount").fit_transform(X)
    base = build_preprocessor("base").fit_transform(X)
    logged = np.log1p(X["Amount"].to_numpy())
    expected = (logged - logged.mean()) / logged.std()
    assert np.allclose(out[:, 1], expected)
    assert np.array_equal(out[:, [0, *range(2, 30)]], base[:, [0, *range(2, 30)]])
    assert np.isfinite(out).all()


def test_log_amount_rejects_negative_amounts_clearly():
    X, _ = split_features_target(frame())
    X.loc[X.index[1], "Amount"] = -5.0
    with pytest.raises(
        ValueError, match="Amount must be >= 0 for log1p; found 1 negative"
    ):
        build_preprocessor("log_amount").fit(X)
    pre = build_preprocessor("log_amount").fit(split_features_target(frame())[0])
    with pytest.raises(ValueError, match="negative"):
        pre.transform(X)


def test_base_admits_any_finite_amount():
    X, _ = split_features_target(frame())
    X.loc[X.index[0], "Amount"] = -5.0
    X.loc[X.index[1], "Amount"] = 1e12
    assert np.isfinite(build_preprocessor("base").fit_transform(X)).all()


def test_constant_columns_stay_finite():
    X, _ = split_features_target(frame(Time=7.0, Amount=3.0, V1=0.0))
    for name in CONFIGS:
        out = build_preprocessor(name).fit_transform(X)
        assert np.isfinite(out).all()
    base = pd.DataFrame(build_preprocessor().fit_transform(X), columns=BASE_NAMES)
    assert (base[["Time", "Amount"]] == 0).all().all()
    assert (base["V1"] == 0).all()


# ----------------------------------------------------------- leakage / fold


def test_extreme_validation_value_does_not_leak_into_fit():
    train = frame(80, seed=1)
    val = frame(30, seed=2)
    val.loc[val.index[0], ["Time", "Amount"]] = [1e9, 1e9]  # extreme only in validation
    X_train, _ = split_features_target(train)
    X_val, _ = split_features_target(val)

    pre = build_preprocessor().fit(X_train)
    scalers = {n: t for n, t, _ in pre.named_steps["columns"].transformers_ if n != "v"}
    before = {
        n: (s.mean_.copy(), s.scale_.copy(), s.n_samples_seen_)
        for n, s in scalers.items()
    }
    out_val = pre.transform(X_val)

    for name, column in (("time", "Time"), ("amount", "Amount")):
        scaler = scalers[name]
        assert scaler.mean_[0] == pytest.approx(X_train[column].mean())
        assert scaler.scale_[0] == pytest.approx(X_train[column].std(ddof=0))
        assert np.array_equal(
            scaler.mean_, before[name][0]
        )  # transform changed nothing
        assert np.array_equal(scaler.scale_, before[name][1])
        assert scaler.n_samples_seen_ == before[name][2] == len(X_train)
    expected = (1e9 - X_train["Time"].mean()) / X_train["Time"].std(ddof=0)
    assert out_val[0, 0] == pytest.approx(expected)
    # Contrast: fitting on train+validation would have changed the statistics.
    leaked = build_preprocessor().fit(pd.concat([X_train, X_val]))
    assert leaked.named_steps["columns"].transformers_[0][1].mean_[0] > 1e6


def test_sklearn_pipeline_compatibility():
    X, _ = split_features_target(frame())
    pipe = Pipeline([("prep", build_preprocessor()), ("id", FunctionTransformer())])
    assert pipe.fit_transform(X).shape == (len(X), 30)
    clone(pipe)  # parameters are cloneable


def test_check_fold_fits_on_training_rows_only(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(range(250), fraud_every=5))
    out = tmp_path / "splits"
    reserve_test(src, out)
    df, folds = development_folds(out / "development.csv", out / "split_metadata.json")
    for name, config in CONFIGS.items():
        for fold in folds:
            r = check_fold(df, fold, config)
            assert r["train_shape"][0] == len(fold.train_idx)
            assert r["validation_shape"][0] == len(fold.val_idx)
            assert r["scalers_fitted_on_training_rows_only"]
            assert r["learned_statistics_match_training_data"]
            assert r["transform_left_statistics_unchanged"]
            assert r["all_finite_train"] and r["all_finite_validation"]
            assert r["config"] == name and "Class" not in r["output_names"]
            assert r["learned_statistics"]["amount"]["n_samples_seen"] == len(
                fold.train_idx
            )


# --------------------------------------------------------------------- CLI


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "fraudlens.preprocessing", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def reserved(tmp_path):
    src = write_dataset(tmp_path / "all.csv", synthetic_rows(range(250), fraud_every=5))
    out = tmp_path / "splits"
    reserve_test(src, out)
    return src, out


def test_cli_ok_for_all_configs_and_deterministic(reserved, tmp_path):
    _, out = reserved
    meta = out / "split_metadata.json"
    before = {p.name: sha(p) for p in out.iterdir()}
    args = ["--input", str(out / "development.csv"), "--metadata", str(meta)]
    ok = run_cli(*args, "--output-dir", str(tmp_path / "r1"))
    assert ok.returncode == 0 and ok.stderr == ""
    assert ok.stdout.count(": train=(") == 9
    assert "OK: preprocessor checks passed" in ok.stdout
    report = json.loads(
        (tmp_path / "r1" / "preprocessing_check.json").read_text("utf-8")
    )
    assert report["all_passed"] and len(report["results"]) == 9
    assert {r["config"] for r in report["results"]} == set(CONFIGS)
    run_cli(*args, "--output-dir", str(tmp_path / "r2"))
    assert sha(tmp_path / "r1" / "preprocessing_check.json") == sha(
        tmp_path / "r2" / "preprocessing_check.json"
    )
    assert {p.name: sha(p) for p in out.iterdir()} == before  # reservation intact


def test_cli_single_config(reserved, tmp_path):
    _, out = reserved
    ok = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
        "--output-dir",
        str(tmp_path / "r"),
        "--config",
        "log_amount",
    )
    assert ok.returncode == 0 and ok.stdout.count("log_amount") == 3
    bad = run_cli("--input", str(out / "development.csv"), "--config", "nope")
    assert bad.returncode == 2 and bad.stdout == ""


def test_cli_rejects_test_full_csv_and_modified_development(reserved, tmp_path):
    src, out = reserved
    meta = str(out / "split_metadata.json")
    rep = tmp_path / "rep"
    for bad in (out / "test.csv", src):
        proc = run_cli(
            "--input", str(bad), "--metadata", meta, "--output-dir", str(rep)
        )
        assert proc.returncode == 1 and proc.stdout == ""
        assert proc.stderr.startswith("FAILED:")
    assert not rep.exists()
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


def test_cli_refuses_report_that_would_overwrite_the_manifest(reserved):
    _, out = reserved
    meta = (out / "split_metadata.json").rename(out / "preprocessing_check.json")
    before = {p.name: sha(p) for p in out.iterdir()}
    proc = run_cli(
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(meta),
        "--output-dir",
        str(out),
    )
    assert proc.returncode == 1 and "is the manifest" in proc.stderr
    assert {p.name: sha(p) for p in out.iterdir()} == before


# ------------------------------------------------- audit regressions (Stage 4)


def test_numeric_strings_give_the_same_float_output_as_numeric_frame():
    X, _ = split_features_target(frame(80))
    as_text = X.astype(str)
    assert (as_text.dtypes == object).all() or all(
        not pd.api.types.is_numeric_dtype(d) for d in as_text.dtypes
    )
    for name in CONFIGS:
        expected = build_preprocessor(name).fit_transform(X)
        got = build_preprocessor(name).fit_transform(as_text)
        assert got.dtype == np.float64 and np.isfinite(got).all()
        assert np.allclose(got, expected, rtol=0, atol=1e-12)
        pre = build_preprocessor(name).fit(as_text)
        assert pre.transform(as_text).dtype == np.float64


def test_guard_returns_validated_numbers_keeping_names_order_and_index():
    X, _ = split_features_target(frame(10))
    text = X[list(reversed(X.columns))].astype(str)
    text.index = [f"row{i}" for i in range(len(text))]
    guard = build_preprocessor().named_steps["guard"].fit(text)
    out = guard.transform(text)
    assert list(out.columns) == INPUT_COLUMNS
    assert list(out.index) == list(text.index)
    assert (out.dtypes == np.float64).all()


def test_non_numeric_text_is_still_rejected():
    X, _ = split_features_target(frame(10))
    bad = X.astype(object)
    bad.loc[bad.index[0], "V5"] = "abc"
    with pytest.raises(ValueError, match="non-numeric"):
        build_preprocessor().fit(bad)
    with pytest.raises(ValueError, match="NaN or infinite"):
        build_preprocessor().fit(
            X.astype(str).replace({X.astype(str).iloc[0, 3]: "nan"})
        )
    with pytest.raises(ValueError, match="NaN or infinite"):
        build_preprocessor().fit(X.assign(V2="inf"))


@pytest.mark.parametrize("config", sorted(CONFIGS))
def test_fitted_preprocessor_survives_in_memory_serialization(config):
    import pickle

    X, _ = split_features_target(frame(80))
    X_new, _ = split_features_target(frame(25, seed=9))
    pre = build_preprocessor(config).fit(X)
    restored = pickle.loads(pickle.dumps(pre))
    assert (
        restored.get_feature_names_out().tolist()
        == pre.get_feature_names_out().tolist()
    )
    assert np.array_equal(restored.transform(X_new), pre.transform(X_new))
    unfitted = pickle.loads(pickle.dumps(build_preprocessor(config)))
    assert np.array_equal(unfitted.fit_transform(X), pre.transform(X))


def test_no_lambda_in_the_preprocessor():
    pre = build_preprocessor("log_amount")
    amount = pre.named_steps["columns"].transformers[1][1]
    func = amount.named_steps["log1p"]
    for fn in (func.func, func.feature_names_out):
        assert fn.__name__ != "<lambda>" and fn.__module__ == "fraudlens.preprocessing"


def _reserved_with_negative_amount(tmp_path):
    rows = synthetic_rows(range(250), fraud_every=5)
    rows[10]["Amount"] = "-12.5"  # allowed by the Stage 1 contract (finite)
    rows[170]["Amount"] = "-3"  # lands in a validation block
    src = write_dataset(tmp_path / "all.csv", rows)
    out = tmp_path / "splits"
    reserve_test(src, out)
    return out


def test_cli_negative_amounts_base_works_and_log_amount_fails_cleanly(tmp_path):
    out = _reserved_with_negative_amount(tmp_path)
    args = [
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
    ]
    ok = run_cli(*args, "--output-dir", str(tmp_path / "ok"), "--config", "base")
    assert ok.returncode == 0 and ok.stderr == ""
    ok = run_cli(*args, "--output-dir", str(tmp_path / "ok2"), "--config", "no_time")
    assert ok.returncode == 0

    rep = tmp_path / "rep"
    bad = run_cli(*args, "--output-dir", str(rep), "--config", "log_amount")
    assert bad.returncode == 1
    assert bad.stdout == ""
    assert bad.stderr.startswith("FAILED: configuration 'log_amount' cannot be applied")
    assert "negative" in bad.stderr and "--config base" in bad.stderr
    assert "Traceback" not in bad.stderr
    assert not rep.exists()  # no report

    every = run_cli(*args, "--output-dir", str(rep))  # default: all configurations
    assert every.returncode == 1 and "Traceback" not in every.stderr
    assert not rep.exists()


def test_cli_negative_amount_failure_keeps_an_existing_report(tmp_path):
    out = _reserved_with_negative_amount(tmp_path)
    args = [
        "--input",
        str(out / "development.csv"),
        "--metadata",
        str(out / "split_metadata.json"),
        "--output-dir",
        str(tmp_path / "rep"),
    ]
    assert run_cli(*args, "--config", "base").returncode == 0
    report = tmp_path / "rep" / "preprocessing_check.json"
    existing = sha(report)
    failed = run_cli(*args, "--config", "log_amount")
    assert failed.returncode == 1
    assert sha(report) == existing  # the earlier report is untouched


def test_unexpected_errors_are_not_hidden(reserved, monkeypatch, tmp_path):
    from fraudlens import preprocessing

    _, out = reserved

    def boom(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(preprocessing, "check_all", boom)
    with pytest.raises(RuntimeError, match="unexpected"):
        preprocessing.main(
            [
                "--input",
                str(out / "development.csv"),
                "--metadata",
                str(out / "split_metadata.json"),
                "--output-dir",
                str(tmp_path / "rep"),
            ]
        )
