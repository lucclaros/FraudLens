"""Reusable scikit-learn preprocessor and its per-fold fitting check.

Input columns are an explicit list (``Time``, ``V1``..``V28``, ``Amount``);
``Class`` is never an input of the transformer. The output order is fixed:
``Time``, ``Amount``, ``V1``..``V28`` (minus ``Time`` when it is excluded).

Base configuration and the reason for each treatment (see docs/DECISIONS.md,
D-007, and docs/EDA_FINDINGS.md):

* ``Time`` is standardized (``StandardScaler``). It is raw elapsed seconds
  (0 to ~145k in development), a scale very different from the other columns.
* ``Amount`` is standardized. The EDA found it strongly right-skewed (skew ~14,
  max ~19.7k) with a median of ~23, so its raw scale dominates the V columns.
* ``V1``..``V28`` pass through unchanged: they are anonymized PCA components
  already centered and mutually almost uncorrelated (max |r| ~0.06), so no
  further treatment is justified by the EDA.

Variants change one decision from the base at a time:

* ``no_time``: drop ``Time``. Folds are temporal, so validation/test ``Time``
  values always lie beyond the training range; a model using ``Time`` has to
  extrapolate, and the EDA saw a day/night cycle in volume.
* ``log_amount``: apply ``log1p`` to ``Amount`` before standardizing, because of
  the skew above. It admits 0 (the EDA found 1,567 zero amounts) and rejects
  negative amounts.

Which variant predicts better is decided in later stages with models.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from fraudlens.ingestion import ValidationError
from fraudlens.reserve import RegisteredInputError
from fraudlens.validation import (
    DEFAULT_METADATA,
    FoldError,
    ProtocolError,
    check_outputs_do_not_overwrite_inputs,
    development_folds,
    verify_manifest,
)

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
INPUT_COLUMNS: list[str] = ["Time", "Amount", *V_COLUMNS]
TARGET_COLUMN = "Class"

DEFAULT_REPORT_DIR = Path("artifacts/preprocessing")
REPORT_JSON = "preprocessing_check.json"

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_UNREADABLE = 2


@dataclass(frozen=True)
class PreprocessorConfig:
    name: str
    include_time: bool = True
    log_amount: bool = False


CONFIGS: dict[str, PreprocessorConfig] = {
    "base": PreprocessorConfig("base"),
    "no_time": PreprocessorConfig("no_time", include_time=False),
    "log_amount": PreprocessorConfig("log_amount", log_amount=True),
}


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` where X has exactly the explicit input columns."""
    return df[INPUT_COLUMNS].copy(), df[TARGET_COLUMN].copy()


class FeatureColumnGuard(BaseEstimator, TransformerMixin):
    """Validate the input columns and return them as float64 in canonical order.

    Rejects ``Class`` (or any other unexpected column), missing columns,
    non-numeric and non-finite values. Numeric strings are converted. The column
    order of the incoming frame does not matter; names and index are kept.
    """

    def _validate(self, X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "the preprocessor needs a pandas DataFrame with named columns"
            )
        columns = list(X.columns)
        if TARGET_COLUMN in columns:
            raise ValueError(
                f"{TARGET_COLUMN!r} must not be an input of the preprocessor; "
                "pass only the feature columns (see split_features_target)"
            )
        unexpected = sorted(set(columns) - set(INPUT_COLUMNS))
        missing = [c for c in INPUT_COLUMNS if c not in columns]
        if unexpected or missing or len(set(columns)) != len(columns):
            raise ValueError(
                f"unexpected columns: {unexpected}; missing columns: {missing}; "
                f"repeated columns: {len(set(columns)) != len(columns)}"
            )
        ordered = X[INPUT_COLUMNS]
        try:
            values = ordered.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("input contains non-numeric values") from exc
        if not np.isfinite(values).all():
            raise ValueError("input contains NaN or infinite values")
        # Return the validated numeric values, never the original objects, so
        # every downstream step (including passthrough) sees float64 columns.
        return pd.DataFrame(values, columns=INPUT_COLUMNS, index=ordered.index)

    def fit(self, X, y=None):
        self._validate(X)
        self.feature_names_in_ = np.array(INPUT_COLUMNS, dtype=object)
        self.n_features_in_ = len(INPUT_COLUMNS)
        return self

    def transform(self, X):
        return self._validate(X)

    def get_feature_names_out(self, input_features=None):
        return np.array(INPUT_COLUMNS, dtype=object)


class NegativeAmountError(ValueError):
    """``log_amount`` met negative amounts (allowed by the Stage 1 contract)."""


class PreprocessingError(Exception):
    """A configuration cannot be applied to the data (an expected failure)."""


def _amount_log_names(transformer, input_features):
    """Output name of the log1p step (module level so the object can be pickled)."""
    return ["Amount_log1p"]


def _log1p_amount(values):
    array = np.asarray(values, dtype=float)
    negative = int((array < 0).sum())
    if negative:
        raise NegativeAmountError(
            f"Amount must be >= 0 for log1p; found {negative} negative value(s)"
        )
    return np.log1p(array)


def build_preprocessor(config: PreprocessorConfig | str = "base") -> Pipeline:
    """Return a new, unfitted preprocessor for ``config``.

    The result is a scikit-learn ``Pipeline`` (guard + ``ColumnTransformer``)
    that can be the first step of a larger ``Pipeline`` with an estimator.
    """
    if isinstance(config, str):
        config = CONFIGS[config]
    if config.log_amount:
        amount = Pipeline(
            [
                (
                    "log1p",
                    FunctionTransformer(
                        _log1p_amount, feature_names_out=_amount_log_names
                    ),
                ),
                ("scale", StandardScaler()),
            ]
        )
    else:
        amount = StandardScaler()
    transformers = []
    if config.include_time:
        transformers.append(("time", StandardScaler(), ["Time"]))
    transformers.append(("amount", amount, ["Amount"]))
    transformers.append(("v", "passthrough", V_COLUMNS))
    columns = ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=False
    )
    return Pipeline([("guard", FeatureColumnGuard()), ("columns", columns)])


# --------------------------------------------------------- per-fold check


def _scalers(preprocessor: Pipeline) -> dict[str, StandardScaler]:
    columns = preprocessor.named_steps["columns"]
    found = {}
    for name, transformer, _ in columns.transformers_:
        if isinstance(transformer, StandardScaler):
            found[name] = transformer
        elif isinstance(transformer, Pipeline):
            found[name] = transformer.named_steps["scale"]
    return found


def _snapshot(scalers: dict[str, StandardScaler]) -> dict:
    return {
        name: {
            "mean": s.mean_.tolist(),
            "scale": s.scale_.tolist(),
            "n_samples_seen": int(s.n_samples_seen_),
        }
        for name, s in scalers.items()
    }


def check_fold(df: pd.DataFrame, fold, config: PreprocessorConfig) -> dict:
    """Fit a new preprocessor on the fold's training rows only, then transform both."""
    X_train, _ = split_features_target(df.iloc[fold.train_idx])
    X_val, _ = split_features_target(df.iloc[fold.val_idx])

    preprocessor = build_preprocessor(config)  # a new object for every fold
    try:
        out_train = preprocessor.fit_transform(X_train)
        scalers = _scalers(preprocessor)
        learned = _snapshot(scalers)
        out_val = preprocessor.transform(X_val)  # never refits
    except NegativeAmountError as exc:
        raise PreprocessingError(
            f"configuration {config.name!r} cannot be applied to fold "
            f"{fold.number}: {exc}. The base and no_time configurations accept "
            "negative amounts; use --config base or --config no_time"
        ) from exc
    unchanged = _snapshot(_scalers(preprocessor)) == learned

    names = preprocessor.get_feature_names_out().tolist()
    train_raw = {
        "time": X_train["Time"].to_numpy(),
        "amount": X_train["Amount"].to_numpy(),
    }
    if config.log_amount:
        train_raw["amount"] = np.log1p(train_raw["amount"])
    stats_match = True
    for key, scaler in scalers.items():
        values = train_raw[key]
        stats_match &= bool(
            np.isclose(scaler.mean_[0], values.mean())
            and np.isclose(scaler.scale_[0], values.std() or 1.0)
        )
    return {
        "fold": fold.number,
        "config": config.name,
        "train_shape": list(out_train.shape),
        "validation_shape": list(out_val.shape),
        "n_output_columns": len(names),
        "output_names": names,
        "all_finite_train": bool(np.isfinite(out_train).all()),
        "all_finite_validation": bool(np.isfinite(out_val).all()),
        "scalers_fitted_on_training_rows_only": all(
            s["n_samples_seen"] == len(fold.train_idx) for s in learned.values()
        ),
        "learned_statistics_match_training_data": stats_match,
        "transform_left_statistics_unchanged": unchanged,
        "learned_statistics": learned,
    }


def check_all(df: pd.DataFrame, folds, config_names: list[str]) -> list[dict]:
    return [
        check_fold(df, fold, CONFIGS[name]) for name in config_names for fold in folds
    ]


def _passed(result: dict) -> bool:
    return (
        result["all_finite_train"]
        and result["all_finite_validation"]
        and result["scalers_fitted_on_training_rows_only"]
        and result["learned_statistics_match_training_data"]
        and result["transform_left_statistics_unchanged"]
        and result["train_shape"][1] == result["validation_shape"][1]
    )


# --------------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fraudlens.preprocessing",
        description="Verify the preprocessor fold by fold on the development partition.",
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="the registered development partition"
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--config",
        choices=[*CONFIGS, "all"],
        default="all",
        help="configuration to check (default: all three)",
    )
    return parser


def run_check(
    input_path: Path, metadata_path: Path, output_dir: Path, config: str = "all"
) -> tuple[list[dict], dict]:
    check_outputs_do_not_overwrite_inputs(
        input_path, metadata_path, output_dir, names=(REPORT_JSON,)
    )
    df, folds = development_folds(input_path, metadata_path)
    manifest = verify_manifest(metadata_path)  # the test file is only hashed
    names = list(CONFIGS) if config == "all" else [config]
    results = check_all(df, folds, names)
    report = {
        "schema_version": 1,
        "scope": "development partition only; the test set was only hashed",
        "development_sha256": manifest["development"]["sha256"],
        "test_integrity": {
            "sha256": manifest["test"]["sha256"],
            "matches_manifest": manifest["test"]["matches_manifest"],
        },
        "input_columns": INPUT_COLUMNS,
        "results": results,
        "all_passed": all(_passed(r) for r in results),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / REPORT_JSON).write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return results, report


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        results, report = run_check(
            args.input, args.metadata, args.output_dir, args.config
        )
    except (
        RegisteredInputError,
        ValidationError,
        FoldError,
        ProtocolError,
        PreprocessingError,
    ) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except OSError as exc:
        print(f"ERROR: {exc.strerror or exc}: {exc.filename}", file=sys.stderr)
        return EXIT_UNREADABLE
    for r in results:
        print(
            f"{r['config']:<11} fold {r['fold']}: train={tuple(r['train_shape'])} "
            f"validation={tuple(r['validation_shape'])} "
            f"finite={r['all_finite_train'] and r['all_finite_validation']} "
            f"fit_on_train_only={r['scalers_fitted_on_training_rows_only']}"
        )
    print(f"Report: {args.output_dir / REPORT_JSON}")
    if not report["all_passed"]:
        print("FAILED: at least one per-fold check did not pass", file=sys.stderr)
        return EXIT_FAILED
    print("OK: preprocessor checks passed for every fold and configuration")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
