"""API client and report loaders for the Stage 11 dashboard (no Streamlit here).

The dashboard never loads the pipeline, never reads a CSV and never decides a
class itself: predictions come from the local API, and the analysis views read
only the two JSON reports of Stages 8 and 9. A report is shown only when its
candidate, pipeline hash and threshold match the model the API reports as active.
"""

import http.client
import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

API_URL_ENV = "FRAUDLENS_API_URL"
EVALUATION_DIR_ENV = "FRAUDLENS_EVALUATION_DIR"
EXPLAINABILITY_DIR_ENV = "FRAUDLENS_EXPLAINABILITY_DIR"
DEFAULT_API_URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
TEST_REPORT = "test_report.json"
EXPLANATION_REPORT = "explanation_report.json"
TIMEOUT_SECONDS = 5.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost"}
DEPLOYMENT_ENV = "FRAUDLENS_DEPLOYMENT"
COMPOSE_API_HOST = "api"  # service name in compose.yaml

FEATURES = ["Time", "Amount", *[f"V{k}" for k in range(1, 29)]]
SYNTHETIC_EXAMPLE = {name: 0.0 for name in FEATURES} | {
    "Time": 406.0,
    "Amount": 12.5,
    "V1": -1.36,
    "V2": -0.07,
    "V4": 5.0,
    "V12": -7.0,
    "V14": -8.0,
}


class ApiUnavailable(Exception):
    """The API cannot be reached or did not answer in time."""


class ApiRejected(Exception):
    """The API rejected the submitted values (422)."""

    def __init__(self, problems: list[dict]):
        super().__init__("the API rejected the input")
        self.problems = problems


class ApiError(Exception):
    """The API answered with something the dashboard cannot use."""


class ReportError(Exception):
    """A report is missing, damaged or belongs to another model."""


@dataclass(frozen=True)
class Health:
    model_id: str
    threshold: float


@dataclass(frozen=True)
class Prediction:
    score: float
    threshold: float
    predicted_class: int
    model_id: str


def api_url() -> str:
    url = os.environ.get(API_URL_ENV, DEFAULT_API_URL).rstrip("/")
    parts = urlsplit(url)
    allowed = LOOPBACK_HOSTS
    if os.environ.get(DEPLOYMENT_ENV) == "compose":
        allowed = allowed | {COMPOSE_API_HOST}
    if parts.scheme != "http" or parts.hostname not in allowed:
        raise ApiError(f"{API_URL_ENV} must be an http address on 127.0.0.1")
    return url


def _is_score(value) -> bool:
    """A JSON number within [0, 1]; booleans, NaN and infinities are not."""
    return type(value) in (int, float) and 0 <= value <= 1


def _request(path: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(api_url() + path)
    if payload is not None:
        request.data = json.dumps(payload).encode()
        request.add_header("content-type", "application/json")
    # No proxy: the request must stay on this machine.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            body = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 422:
            raise ApiRejected(_problems(exc)) from None
        raise ApiError(f"the API answered with HTTP {exc.code}") from None
    except http.client.HTTPException:
        raise ApiError("the API response was incomplete or malformed") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        raise ApiUnavailable(
            f"the API at {api_url()} is not reachable or did not answer within "
            f"{TIMEOUT_SECONDS:g} seconds"
        ) from None
    except (ValueError, RecursionError):
        raise ApiError("the API returned a response that is not JSON") from None
    if not isinstance(body, dict):
        raise ApiError("the API returned an unexpected response")
    return body


def _problems(error: urllib.error.HTTPError) -> list[dict]:
    try:
        detail = json.load(error)["detail"]
        return [
            {"field": str(d["field"]), "message": str(d["message"])} for d in detail
        ]
    except (ValueError, KeyError, TypeError, OSError):
        return [{"field": "request", "message": "the input was rejected"}]


def get_health() -> Health:
    body = _request("/health")
    if not (
        body.get("model_loaded") is True
        and isinstance(body.get("model_id"), str)
        and _is_score(body.get("threshold"))
    ):
        raise ApiError("the API health response is not valid")
    return Health(body["model_id"], float(body["threshold"]))


def predict(transaction: dict) -> Prediction:
    body = _request("/predict", transaction)
    if not (
        _is_score(body.get("score"))
        and _is_score(body.get("threshold"))
        and type(body.get("predicted_class")) is int
        and body["predicted_class"] in (0, 1)
        and isinstance(body.get("model_id"), str)
    ):
        raise ApiError("the API prediction response is not valid")
    return Prediction(
        float(body["score"]),
        float(body["threshold"]),
        body["predicted_class"],
        body["model_id"],
    )


# ---------------------------------------------------------------- reports
#
# Every value a view renders is declared here with its type. Strict mode refuses
# text or booleans where a number is expected, NaN and infinities are refused, and
# undeclared fields are dropped, so a view only ever receives validated data.


class _Schema(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="ignore")


Count = Annotated[int, Field(ge=0, le=10**12)]
Unit = Annotated[float, Field(ge=0, le=1)]
NonNegative = Annotated[float, Field(ge=0)]


class _Report(_Schema):
    selected_candidate: str
    pipeline_sha256: Annotated[str, Field(min_length=64, max_length=64)]


class _Threshold(_Schema):
    value: Unit


class _Test(_Schema):
    rows: Count
    min_time: NonNegative
    max_time: NonNegative


class _Confusion(_Schema):
    tn: Count
    fp: Count
    fn: Count
    tp: Count


class _Metrics(_Schema):
    average_precision: Unit
    precision: Unit
    recall: Unit
    f1: Unit
    confusion: _Confusion
    validation_rows: Count
    validation_positives: Count
    predicted_positive: Count
    threshold: Unit


class _PerformanceReport(_Report):
    threshold: _Threshold
    test: _Test
    metrics: _Metrics
    limitations: list[str]


class _Importance(_Schema):
    feature: str
    mean_abs_shap_sample: NonNegative
    mean_abs_shap_class_1: NonNegative
    note: str = ""


class _Global(_Schema):
    sample_rows: Count
    class_1_rows: Count
    top_features: Annotated[list[_Importance], Field(min_length=1)]


class _Reconstruction(_Schema):
    tolerance: NonNegative


class _Case(_Schema):
    row_position: Count
    role: str
    score: Unit
    base_value: float
    threshold: Unit
    decision: str
    label: Annotated[int, Field(ge=0, le=1)]
    features: dict[str, float]
    contributions: dict[str, float]


class _ExplanationReport(_Report):
    threshold: Unit
    caveats: list[str]
    reconstruction: _Reconstruction
    global_: _Global = Field(alias="global")
    local: list[dict]


def _directory(env: str, default: str) -> Path:
    return Path(os.environ.get(env) or ROOT / default)


def _load(path: Path, schema: type[_Report], what: str) -> _Report:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ReportError(f"report not found: {path.name}") from None
    except (OSError, ValueError, RecursionError):
        raise ReportError(f"report is damaged or unreadable: {path.name}") from None
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        where = ".".join(str(x) for x in exc.errors()[0]["loc"]) or "top level"
        raise ReportError(
            f"the {what} report is incomplete or damaged (invalid field: {where})"
        ) from None


def _check_model(report: _Report, threshold: float, health: Health) -> None:
    identity = f"{report.selected_candidate}-{report.pipeline_sha256[:12]}"
    if identity != health.model_id:
        raise ReportError(
            f"the report belongs to another model ({identity}); the active "
            f"model is {health.model_id}"
        )
    if threshold != health.threshold:
        raise ReportError(
            "the report was produced with a different threshold than the active one"
        )


def load_performance(health: Health) -> dict:
    """The Stage 8 test report, validated, consistent and bound to the model."""
    report = _load(
        _directory(EVALUATION_DIR_ENV, "artifacts/evaluation") / TEST_REPORT,
        _PerformanceReport,
        "test",
    )
    metrics, test = report.metrics, report.test
    c = metrics.confusion
    consistent = (
        c.tn + c.fp + c.fn + c.tp == test.rows == metrics.validation_rows
        and c.tp + c.fn == metrics.validation_positives > 0
        and c.tp + c.fp == metrics.predicted_positive > 0
        and math.isclose(
            metrics.precision, c.tp / metrics.predicted_positive, abs_tol=1e-9
        )
        and math.isclose(
            metrics.recall, c.tp / metrics.validation_positives, abs_tol=1e-9
        )
        and metrics.threshold == report.threshold.value
        and test.min_time <= test.max_time
    )
    if not consistent:
        raise ReportError("the test report is internally inconsistent")
    _check_model(report, report.threshold.value, health)
    return report.model_dump()


def load_explanations(health: Health) -> dict:
    """The Stage 9 report (global importance and development cases), bound too."""
    report = _load(
        _directory(EXPLAINABILITY_DIR_ENV, "artifacts/explainability")
        / EXPLANATION_REPORT,
        _ExplanationReport,
        "explanation",
    )
    try:
        # A side of the threshold without rows is recorded with a null position.
        cases = [
            _Case.model_validate(case)
            for case in report.local
            if case.get("row_position") is not None
        ]
    except ValidationError as exc:
        where = ".".join(str(x) for x in exc.errors()[0]["loc"])
        raise ReportError(
            f"the explanation report is incomplete or damaged (invalid field: {where})"
        ) from None
    consistent = all(
        r.feature in FEATURES for r in report.global_.top_features
    ) and all(
        set(case.contributions) == set(FEATURES) == set(case.features)
        and abs(case.base_value + sum(case.contributions.values()) - case.score)
        <= report.reconstruction.tolerance + 1e-8
        and case.threshold == report.threshold
        for case in cases
    )
    if not consistent:
        raise ReportError("the explanation report is internally inconsistent")
    _check_model(report, report.threshold, health)
    checked = report.model_dump(by_alias=True)
    checked["local"] = [case.model_dump() for case in cases]
    return checked
