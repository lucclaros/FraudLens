"""Local FastAPI service for the pipeline and threshold fixed in Stage 8 (Stage 10).

Start it with ``python -m fraudlens.api``, which binds 127.0.0.1 (only the
Compose deployment mode binds the container network). The pipeline is
loaded once, when the application is created, after its manifest, pipeline hash,
threshold report and library versions have been verified. Nothing is retrained,
the threshold is never changed, and no CSV is read: only the artifacts that
``python -m fraudlens.evaluation prepare`` wrote are needed. The reservation
manifest, when present, is used only to cross-check provenance.

Request contents are never logged and never echoed back in error responses.
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from fraudlens.evaluation import (
    DEFAULT_OUTPUT_DIR,
    EvaluationError,
    verify_fixed_pipeline,
)
from fraudlens.validation import DEFAULT_METADATA

MODEL_DIR_ENV = "FRAUDLENS_MODEL_DIR"
METADATA_ENV = "FRAUDLENS_RESERVATION_MANIFEST"
HOST = "127.0.0.1"
DEPLOYMENT_ENV = "FRAUDLENS_DEPLOYMENT"
DEFAULT_PORT = 8000
EXPECTED_FEATURES = ["Time", "Amount", *[f"V{k}" for k in range(1, 29)]]
FLOAT32_MAX = float(np.finfo(np.float32).max)  # the trees work in float32

EXIT_OK = 0
EXIT_FAILED = 1

SCORE_DESCRIPTION = (
    "Uncalibrated output of predict_proba for Class 1 (fraud), between 0 and 1. "
    "In this Random Forest it is the average of the trees' estimates. It is not a "
    "calibrated probability of fraud."
)


CANDIDATE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}")


class ApiStartupError(Exception):
    """The fixed artifacts are missing, were modified or cannot be served."""


class PredictionResponse(BaseModel):
    score: float = Field(description=SCORE_DESCRIPTION)
    threshold: float = Field(
        description="Threshold fixed in Stage 8; the decision is score >= threshold."
    )
    predicted_class: int = Field(description="1 if score >= threshold, otherwise 0.")
    model_id: str = Field(description="Selected candidate and pipeline hash prefix.")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_id: str
    threshold: float
    provenance_checked_against_reservation: bool


def _transaction_model(features: list[str]) -> type[BaseModel]:
    number = Annotated[
        float,
        Field(strict=True, allow_inf_nan=False, ge=-FLOAT32_MAX, le=FLOAT32_MAX),
    ]
    fields = {name: (number, ...) for name in features}
    example = {name: 0.0 for name in features}
    example.update({"Time": 406.0, "Amount": 12.5, "V1": -1.36, "V2": -0.07})
    return create_model(
        "Transaction",
        __config__=ConfigDict(extra="forbid", json_schema_extra={"example": example}),
        __doc__=(
            "One transaction: Time, Amount and V1..V28, all finite numbers. "
            "Missing, extra (including Class), boolean or text values are rejected."
        ),
        **fields,
    )


def check_identity(model_dir: Path, manifest: dict) -> str:
    """The manifest's selected_candidate must be valid and match the verified report."""
    name = manifest.get("selected_candidate")
    if not isinstance(name, str) or not CANDIDATE_NAME.fullmatch(name):
        raise ApiStartupError(
            "cannot start: selected_candidate in the evaluation manifest is missing "
            "or not a valid model name"
        )
    try:
        report = json.loads(
            (model_dir / manifest["files"]["threshold_selection"]["file"]).read_text(
                encoding="utf-8"
            )
        )
        recorded = report.get("selected_candidate")
    except (OSError, ValueError, KeyError, AttributeError):
        recorded = None
    if recorded != name:
        raise ApiStartupError(
            f"cannot start: the manifest names the model {name!r} but the verified "
            f"threshold report names {recorded!r}"
        )
    return name


def load_model(model_dir: Path, metadata_path: Path | None) -> dict:
    """Verify and load the fixed pipeline; raise ApiStartupError with a clear reason."""
    reservation = (
        metadata_path if metadata_path is not None and metadata_path.is_file() else None
    )
    try:
        manifest = verify_fixed_pipeline(model_dir, reservation)
    except (EvaluationError, KeyError, TypeError, OSError) as exc:
        raise ApiStartupError(
            f"cannot start: the fixed artifacts in {model_dir} are missing or were "
            f"modified ({exc}). Regenerate them with "
            "'python -m fraudlens.evaluation prepare'."
        ) from None
    candidate = check_identity(model_dir, manifest)
    try:
        pipeline = joblib.load(model_dir / manifest["files"]["pipeline"]["file"])
        preprocessor, model = pipeline[:-1], pipeline.named_steps["model"]
        features = [str(n) for n in preprocessor.get_feature_names_out()]
        classes = list(model.classes_)
        positive = classes.index(1)
    except Exception as exc:  # noqa: BLE001 - any unreadable pipeline is a startup error
        raise ApiStartupError(
            f"cannot start: the saved pipeline cannot be used ({exc})"
        ) from None
    if sorted(features) != sorted(EXPECTED_FEATURES) or classes != [0, 1]:
        raise ApiStartupError(
            "cannot start: the saved pipeline does not take Time, Amount and V1..V28 "
            "or does not predict Classes 0 and 1"
        )
    threshold = manifest["threshold"]["value"]
    return {
        "pipeline": pipeline,
        "features": features,
        "positive": positive,
        "threshold": float(threshold),
        "model_id": (f"{candidate}-{manifest['files']['pipeline']['sha256'][:12]}"),
        "reservation_checked": reservation is not None,
    }


def create_app(
    model_dir: Path | None = None, metadata_path: Path | None = None
) -> FastAPI:
    """Build the application; the pipeline is verified and loaded here, once."""
    model_dir = Path(model_dir or os.environ.get(MODEL_DIR_ENV) or DEFAULT_OUTPUT_DIR)
    if metadata_path is None:
        env = os.environ.get(METADATA_ENV)
        metadata_path = Path(env) if env else DEFAULT_METADATA
    state = load_model(model_dir, Path(metadata_path))
    Transaction = _transaction_model(state["features"])

    app = FastAPI(
        title="FraudLens API",
        version="1.0.0",
        description=(
            "Local, educational service for the fraud-detection pipeline fixed in "
            "Stage 8. The score is an uncalibrated model score, not a probability, "
            "and the threshold is a cut on that scale. Not for real decisions."
        ),
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # Only where and why: never the submitted values.
        problems = [
            {
                "field": ".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]),
                "type": e["type"],
                "message": e["msg"],
            }
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": problems})

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_id=state["model_id"],
            threshold=state["threshold"],
            provenance_checked_against_reservation=state["reservation_checked"],
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={422: {"description": "Invalid transaction"}},
    )
    def predict(transaction: Transaction) -> PredictionResponse:  # type: ignore[valid-type]
        values = transaction.model_dump()
        row = pd.DataFrame(
            [[values[n] for n in state["features"]]], columns=state["features"]
        )
        try:
            score = float(state["pipeline"].predict_proba(row)[0, state["positive"]])
        except ValueError:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": [
                        {
                            "field": "transaction",
                            "type": "value_out_of_range",
                            "message": "a value cannot be processed by the model",
                        }
                    ]
                },
            )
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            return JSONResponse(
                status_code=500,
                content={"detail": "the model returned an invalid score"},
            )
        threshold = state["threshold"]
        return PredictionResponse(
            score=score,
            threshold=threshold,
            predicted_class=int(score >= threshold),  # no rounding before comparing
            model_id=state["model_id"],
        )

    app.state.model = state
    return app


def bind_host() -> str:
    """Loopback, except inside Compose, where the host publishes 127.0.0.1 only."""
    return "0.0.0.0" if os.environ.get(DEPLOYMENT_ENV) == "compose" else HOST


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve the fixed FraudLens pipeline locally."
    )
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--reservation-manifest", type=Path, default=None)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        print("error: --port must be between 1 and 65535", file=sys.stderr)
        return EXIT_FAILED
    try:
        app = create_app(args.model_dir, args.reservation_manifest)
    except ApiStartupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    import uvicorn

    uvicorn.run(app, host=bind_host(), port=args.port, log_level="warning")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
