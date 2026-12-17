import json
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fraudlens import dashboard_charts as charts
from fraudlens import dashboard_client as client

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "fraudlens" / "dashboard.py")
SHA = "ab" * 32
MODEL = f"rf_test-{SHA[:12]}"
THRESHOLD = 0.4480333144627815
# A score that equals the threshold when rounded but is below it unrounded.
NEAR = THRESHOLD - 1e-12


class Fake:
    """Simulated API: records requests and answers with configurable values."""

    def __init__(self):
        self.health = {"model_loaded": True, "model_id": MODEL, "threshold": THRESHOLD}
        self.status, self.body = 200, None
        self.requests = []
        self.respond(NEAR, 0)

    def respond(self, score, predicted_class, status=200):
        self.status = status
        self.body = {
            "score": score,
            "threshold": THRESHOLD,
            "predicted_class": predicted_class,
            "model_id": MODEL,
        }


@pytest.fixture
def api(monkeypatch):
    fake = Fake()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, fake.health)

        def do_POST(self):
            size = int(self.headers["content-length"])
            fake.requests.append(json.loads(self.rfile.read(size)))
            self.reply(fake.status, fake.body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(client.API_URL_ENV, f"http://127.0.0.1:{server.server_port}")
    yield fake
    server.shutdown()
    server.server_close()


def performance_report():
    confusion = {"tn": 90, "fp": 2, "fn": 3, "tp": 5}
    return {
        "selected_candidate": "rf_test",
        "pipeline_sha256": SHA,
        "threshold": {"value": THRESHOLD},
        "test": {"rows": 100, "min_time": 1.0, "max_time": 2.0},
        "limitations": ["A synthetic limitation."],
        "metrics": {
            "average_precision": 0.75,
            "precision": 5 / 7,
            "recall": 5 / 8,
            "f1": 0.6667,
            "confusion": confusion,
            "validation_rows": 100,
            "validation_positives": 8,
            "predicted_positive": 7,
            "threshold": THRESHOLD,
        },
    }


def explanation_report():
    contributions = {name: 0.0 for name in client.FEATURES} | {"V14": 0.3, "V4": -0.1}
    features = {name: 1.0 for name in client.FEATURES}
    return {
        "selected_candidate": "rf_test",
        "pipeline_sha256": SHA,
        "threshold": THRESHOLD,
        "caveats": ["A synthetic caveat."],
        "reconstruction": {"tolerance": 1e-6},
        "global": {
            "sample_rows": 50,
            "class_1_rows": 5,
            "top_features": [
                {
                    "feature": "V14",
                    "mean_abs_shap_sample": 0.2,
                    "mean_abs_shap_class_1": 0.4,
                }
            ],
        },
        "local": [
            {
                "role": "highest_score",
                "row_position": 12,
                "score": 0.21,
                "base_value": 0.01,
                "threshold": THRESHOLD,
                "decision": "Class 0 (not flagged)",
                "label": 0,
                "features": features,
                "contributions": contributions,
            }
        ],
    }


@pytest.fixture
def reports(tmp_path, monkeypatch):
    evaluation, explain = tmp_path / "evaluation", tmp_path / "explain"
    evaluation.mkdir()
    explain.mkdir()
    (evaluation / client.TEST_REPORT).write_text(json.dumps(performance_report()))
    (explain / client.EXPLANATION_REPORT).write_text(json.dumps(explanation_report()))
    monkeypatch.setenv(client.EVALUATION_DIR_ENV, str(evaluation))
    monkeypatch.setenv(client.EXPLAINABILITY_DIR_ENV, str(explain))
    return {
        "performance": evaluation / client.TEST_REPORT,
        "explain": explain / client.EXPLANATION_REPORT,
    }


def app():
    return AppTest.from_file(APP, default_timeout=60).run()


def texts(at):
    kinds = (at.markdown, at.error, at.success, at.info, at.warning, at.caption)
    return " ".join(str(e.value) for kind in kinds for e in kind)


def metrics(at):
    return {m.label: m.value for m in at.metric}


def button(at, label):
    return next(b for b in at.button if b.label == label)


def view(at, name):
    return at.sidebar.radio[0].set_value(name).run()


def submit(at):
    return button(at, "Score transaction").click().run()


# ---------------------------------------------------------------- scoring


def test_example_loads_all_30_fields_and_sends_them(api, reports):
    at = app()
    assert len(at.number_input) == 30
    at = button(at, "Load synthetic example").click().run()
    assert at.number_input(key="in_V14").value == -8.0
    at = submit(at)
    assert not at.exception
    assert api.requests == [client.SYNTHETIC_EXAMPLE]


def test_edited_values_are_sent_exactly(api, reports):
    at = app()
    at.number_input(key="in_V28").set_value(0.123456789012)
    at.number_input(key="in_Amount").set_value(99.99)
    at = submit(at)
    assert api.requests[-1]["V28"] == 0.123456789012
    assert api.requests[-1]["Amount"] == 99.99


@pytest.mark.parametrize(("score", "predicted"), [(NEAR, 0), (THRESHOLD, 1), (0.1, 1)])
def test_shows_the_api_score_threshold_and_class(api, reports, score, predicted):
    api.respond(score, predicted)  # the class is the API's, even if it looks odd
    at = submit(app())
    shown = metrics(at)
    assert shown["Model score (uncalibrated)"] == repr(score)
    assert shown["Threshold"] == repr(THRESHOLD)
    expected = "1 · flagged" if predicted else "0 · not flagged"
    assert shown["Predicted class (from the API)"] == expected
    assert "not a calibrated probability" in texts(at)


def test_api_down_shows_a_clear_error_and_disables_scoring(monkeypatch, reports):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv(client.API_URL_ENV, f"http://127.0.0.1:{port}")
    at = app()
    assert not at.exception
    assert "Scoring is unavailable" in texts(at) and "not reachable" in texts(at)
    assert button(at, "Score transaction").disabled
    for name in ("Model performance", "Explainability"):
        at = view(at, name)
        assert "not available" in texts(at)


def test_rejected_input_lists_field_and_reason_without_a_result(api, reports):
    api.status = 422
    api.body = {"detail": [{"field": "V1", "message": "Input should be finite"}]}
    at = submit(app())
    assert not at.exception
    assert "rejected the input" in texts(at)
    assert "**V1**: Input should be finite" in texts(at)
    assert not at.metric


@pytest.mark.parametrize(
    "setup",
    [
        lambda api: setattr(api, "status", 500),
        lambda api: api.body.pop("score"),
    ],
)
def test_bad_api_answers_show_no_result(api, reports, setup):
    setup(api)
    at = submit(app())
    assert not at.exception and "No result" in texts(at) and not at.metric


def test_timeout_is_reported(api, reports, monkeypatch):
    with socket.socket() as silent:  # accepts the connection, never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        url = f"http://127.0.0.1:{silent.getsockname()[1]}"
        monkeypatch.setenv(client.API_URL_ENV, url)
        monkeypatch.setattr(client, "TIMEOUT_SECONDS", 0.3)
        with pytest.raises(client.ApiUnavailable, match="0.3 seconds"):
            client.get_health()


def test_only_loopback_api_addresses_are_accepted(monkeypatch):
    monkeypatch.setenv(client.API_URL_ENV, "http://example.com:8000")
    with pytest.raises(client.ApiError, match=r"127\.0\.0\.1"):
        client.get_health()


# ---------------------------------------------------------------- analysis


def test_performance_view_shows_the_report(api, reports):
    at = view(app(), "Model performance")
    assert not at.exception
    shown = metrics(at)
    assert shown["Average Precision"] == "0.7500"
    assert shown["Precision"] == "0.7143" and shown["Recall"] == "0.6250"
    assert shown["F1"] == "0.6667"
    assert [shown[k] for k in ("True negatives", "False positives")] == ["90", "2"]
    assert [shown[k] for k in ("False negatives", "True positives")] == ["3", "5"]
    assert "reserved test set" in texts(at) and "8 are Class 1" in texts(at)
    assert "A synthetic limitation." in texts(at)


def test_explain_view_shows_development_cases_only(api, reports):
    at = submit(app())
    at = view(at, "Explainability")
    assert not at.exception
    assert "do not explain the transaction you submitted" in texts(at)
    assert at.selectbox[0].format_func(0) == "Development row 12: highest score"
    assert metrics(at)["Score (in-sample)"] == "0.210000"
    assert "A synthetic caveat." in texts(at)


def edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


DEFECTS = {
    "missing": lambda p: p.unlink(),
    "not_json": lambda p: p.write_text("{broken"),
    "incomplete": lambda p: p.write_text("{}"),
    "other_hash": lambda p: edit(p, lambda d: d.update(pipeline_sha256="cd" * 32)),
    "other_name": lambda p: edit(p, lambda d: d.update(selected_candidate="other")),
}


@pytest.mark.parametrize("defect", DEFECTS)
@pytest.mark.parametrize(
    ("which", "name"),
    [("performance", "Model performance"), ("explain", "Explainability")],
)
def test_bad_report_blocks_only_its_view(api, reports, defect, which, name):
    DEFECTS[defect](reports[which])
    at = view(app(), name)
    assert not at.exception
    assert f"The {name} view is not available" in texts(at)
    assert not at.metric
    other = {"Model performance", "Explainability"} - {name}
    at = view(at, other.pop())
    assert not at.exception and at.metric
    at = view(at, "Transaction scoring")
    at = submit(at)
    assert metrics(at)["Model score (uncalibrated)"] == repr(NEAR)


@pytest.mark.parametrize(
    ("which", "change"),
    [
        ("performance", lambda d: d["metrics"]["confusion"].update(tp=6)),
        ("performance", lambda d: d["metrics"].update(precision=0.9)),
        ("performance", lambda d: d["threshold"].update(value=0.5)),
        ("explain", lambda d: d["local"][0].update(score=0.9)),
        ("explain", lambda d: d.update(threshold=0.5)),
    ],
)
def test_inconsistent_or_wrong_threshold_reports_are_refused(
    api, reports, which, change
):
    edit(reports[which], change)
    loader = (
        client.load_performance if which == "performance" else client.load_explanations
    )
    with pytest.raises(client.ReportError):
        loader(client.get_health())


# ------------------------------------------------------- invalid contents


HUGE = 10**400
NAMES = {"performance": "Model performance", "explain": "Explainability"}


def put(*path, value):
    def change(data):
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value

    return change


BAD_VALUES = [
    ("performance", put("test", "min_time", value="early")),
    ("performance", put("test", "min_time", value=None)),
    ("performance", put("test", "max_time", value=float("nan"))),
    ("performance", put("test", "max_time", value=HUGE)),
    ("performance", put("test", "rows", value="100")),
    ("performance", put("metrics", "f1", value=True)),
    ("performance", put("metrics", "recall", value="0.6")),
    ("performance", put("metrics", "average_precision", value=float("inf"))),
    ("performance", put("metrics", "confusion", "tn", value=90.0)),
    ("performance", put("metrics", "validation_positives", value="8")),
    ("performance", put("limitations", value="text, not a list")),
    ("performance", put("limitations", value=[{"a": 1}])),
    ("explain", put("local", 0, "features", "V14", value="high")),
    ("explain", put("local", 0, "features", "V14", value=float("nan"))),
    ("explain", put("local", 0, "features", "V14", value=None)),
    ("explain", put("local", 0, "contributions", "V14", value="0.3")),
    ("explain", put("local", 0, "score", value=True)),
    ("explain", put("local", 0, "base_value", value=HUGE)),
    ("explain", put("local", 0, "row_position", value="12")),
    ("explain", put("local", 0, "label", value=True)),
    ("explain", put("local", 0, "role", value=5)),
    ("explain", put("local", value=["not a case"])),
    ("explain", put("local", value=None)),
    ("explain", put("global", "sample_rows", value="50")),
    ("explain", put("global", "top_features", value=[])),
    ("explain", put("global", "top_features", 0, "feature", value=["V14"])),
    ("explain", put("global", "top_features", 0, "mean_abs_shap_sample", value="x")),
    ("explain", put("caveats", value=3)),
    ("explain", put("reconstruction", "tolerance", value="1e-6")),
]


@pytest.mark.parametrize(("which", "change"), BAD_VALUES)
def test_wrong_types_make_only_that_view_unavailable(api, reports, which, change):
    edit(reports[which], change)
    at = view(app(), NAMES[which])
    assert not at.exception
    assert f"The {NAMES[which]} view is not available" in texts(at)
    assert not at.metric
    at = submit(view(at, "Transaction scoring"))
    assert not at.exception
    assert metrics(at)["Model score (uncalibrated)"] == repr(NEAR)


def test_unused_extra_fields_cannot_break_a_view(api, reports):
    edit(reports["explain"], put("global", "top_features", 0, "extra", value=[{}]))
    at = view(app(), "Explainability")
    assert not at.exception and at.metric


def test_deeply_nested_report_is_damaged_not_a_crash(api, reports):
    reports["performance"].write_text("[" * 100_000)
    at = view(app(), "Model performance")
    assert not at.exception and "not available" in texts(at)


def body(**change):
    base = {"score": 0.2, "threshold": 0.4, "predicted_class": 0, "model_id": "m"}
    return base | change


BAD_ANSWERS = [
    body(score=-0.1),
    body(score=1.1),
    body(score=float("nan")),
    body(score=float("inf")),
    body(score=HUGE),
    body(score="0.2"),
    body(score=True),
    body(score=None),
    body(threshold=-1),
    body(threshold=1.5),
    body(threshold=float("nan")),
    body(threshold=False),
    body(threshold="0.4"),
    body(predicted_class=True),
    body(predicted_class=False),
    body(predicted_class=1.0),
    body(predicted_class=2),
    body(predicted_class="1"),
    body(model_id=7),
]


@pytest.mark.parametrize("answer", BAD_ANSWERS)
def test_invalid_predict_answers_show_an_error_and_no_prediction(api, reports, answer):
    api.body = answer
    at = submit(app())
    assert not at.exception
    assert "No result" in texts(at) and not at.metric
    assert "Result for the last" not in " ".join(s.value for s in at.subheader)


def test_an_earlier_result_disappears_after_an_invalid_answer(api, reports):
    at = submit(app())
    assert at.metric
    api.body = body(score=2)
    at = submit(at)
    assert not at.metric and "No result" in texts(at)


@pytest.mark.parametrize("score", [0, 1, 0.0, 1.0])
def test_the_bounds_of_the_score_range_are_valid(api, reports, score):
    api.body = body(score=score, threshold=score)
    assert client.predict(client.SYNTHETIC_EXAMPLE).score == score


@pytest.mark.parametrize("threshold", [HUGE, 2, float("nan")])
def test_invalid_health_threshold_is_reported(api, reports, threshold):
    api.health = api.health | {"threshold": threshold}
    at = app()
    assert not at.exception and "health response is not valid" in texts(at)


# ------------------------------------------------------------- separation


def test_the_dashboard_never_loads_the_pipeline_or_reads_csv():
    code = (
        "import sys; import fraudlens.dashboard_client, fraudlens.dashboard_charts; "
        "print([m for m in ('joblib', 'sklearn', 'shap') if m in sys.modules])"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.stdout.strip() == "[]"
    for name in ("dashboard.py", "dashboard_client.py", "dashboard_charts.py"):
        source = (ROOT / "fraudlens" / name).read_text(encoding="utf-8")
        for banned in ("joblib", "read_csv", "pipeline.joblib", "sklearn", ".csv"):
            assert banned not in source, (name, banned)


def test_score_figure_places_score_and_threshold():
    fig = charts.score_figure(NEAR, THRESHOLD)
    assert fig.data[0].x == (NEAR,)
    assert any(s.x0 == s.x1 == THRESHOLD for s in fig.layout.shapes)
