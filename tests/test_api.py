import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraudlens.api import (
    EXPECTED_FEATURES,
    ApiStartupError,
    create_app,
)
from tests.test_explain import build_tree

ROOT = Path(__file__).resolve().parents[1]
MARK = 123456.789  # a distinctive value that must never appear in logs or errors


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    return build_tree(tmp_path_factory.mktemp("s10"), ["rf_max_depth_8"])


@pytest.fixture
def work(tree, tmp_path):
    shutil.copytree(tree, tmp_path / "w")
    return tmp_path / "w"


def meta(root):
    return root / "splits" / "split_metadata.json"


def transaction(root, row=0):
    dev = pd.read_csv(root / "splits" / "development.csv")
    record = dev.iloc[row][EXPECTED_FEATURES]
    return {k: float(v) for k, v in record.items()}


@pytest.fixture
def client(work):
    with TestClient(create_app(work / "evaluation", meta(work))) as c:
        c.root = work
        yield c


def test_health_confirms_the_model_is_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["provenance_checked_against_reservation"] is True
    manifest = json.loads(
        (client.root / "evaluation" / "evaluation_manifest.json").read_text()
    )
    assert body["threshold"] == manifest["threshold"]["value"]
    assert body["model_id"].startswith(manifest["selected_candidate"] + "-")


def test_valid_prediction_matches_the_pipeline(client):
    root = client.root
    pipeline = joblib.load(root / "evaluation" / "pipeline.joblib")
    manifest = json.loads(
        (root / "evaluation" / "evaluation_manifest.json").read_text()
    )
    threshold = manifest["threshold"]["value"]
    for row in range(0, 40, 7):
        tx = transaction(root, row)
        r = client.post("/predict", json=tx)
        assert r.status_code == 200
        body = r.json()
        direct = float(pipeline.predict_proba(pd.DataFrame([tx]))[0, 1])
        assert body["score"] == direct
        assert body["threshold"] == threshold
        assert body["predicted_class"] == int(direct >= threshold)
        assert set(body) == {"score", "threshold", "predicted_class", "model_id"}


def test_key_order_does_not_matter_and_integers_are_accepted(client):
    tx = transaction(client.root)
    shuffled = dict(reversed(list(tx.items())))
    a, b = client.post("/predict", json=tx), client.post("/predict", json=shuffled)
    assert a.json() == b.json()
    ints = {**tx, "Time": 100, "Amount": 5}
    assert client.post("/predict", json=ints).status_code == 200


def test_decision_at_equality_uses_the_unrounded_score(client):
    tx = transaction(client.root)
    score = client.post("/predict", json=tx).json()["score"]
    state = client.app.state.model
    original = state["threshold"]
    try:
        state["threshold"] = score  # score == threshold -> flagged
        assert client.post("/predict", json=tx).json()["predicted_class"] == 1
        state["threshold"] = score + 1e-12  # just above -> not flagged, no rounding
        assert client.post("/predict", json=tx).json()["predicted_class"] == 0
    finally:
        state["threshold"] = original


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: {k: v for k, v in t.items() if k != "V7"},
        lambda t: {**t, "Class": 0},
        lambda t: {**t, "Extra": 1.0},
        lambda t: {**t, "Amount": True},
        lambda t: {**t, "V3": "1.5"},
        lambda t: {**t, "V3": None},
        lambda t: {**t, "V3": [1.0]},
        lambda t: {**t, "V3": 1e39},  # finite but beyond the model's float32 range
        lambda t: {},
    ],
)
def test_invalid_transactions_are_rejected_with_422(client, mutate):
    tx = {**transaction(client.root), "Amount": MARK}
    r = client.post("/predict", json=mutate(tx))
    assert r.status_code == 422
    assert str(MARK) not in r.text and "123456" not in r.text
    assert r.json()["detail"]


@pytest.mark.parametrize("literal", ["1e309", "-1e309", "NaN", "Infinity", "-Infinity"])
def test_non_finite_values_get_a_controlled_422(client, literal):
    tx = transaction(client.root)
    fields = ", ".join(f'"{k}": {v!r}' for k, v in tx.items() if k != "V1")
    body = f'{{{fields}, "V1": {literal}}}'
    r = client.post(
        "/predict", content=body, headers={"content-type": "application/json"}
    )
    assert r.status_code == 422
    assert r.json()["detail"][0]["field"] == "V1"


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"Time": '])
def test_malformed_bodies_get_422(client, content):
    r = client.post(
        "/predict", content=content, headers={"content-type": "application/json"}
    )
    assert r.status_code == 422


def test_request_contents_are_not_logged(client, caplog, capsys):
    tx = {**transaction(client.root), "V2": MARK}
    with caplog.at_level(logging.DEBUG):
        client.post("/predict", json=tx)
        client.post("/predict", json={**tx, "Class": MARK})
    out = capsys.readouterr()
    assert "123456" not in caplog.text + out.out + out.err


def test_docs_and_schema_describe_the_contract(client):
    page = client.get("/docs")
    assert page.status_code == 200 and "swagger" in page.text.lower()
    schema = client.get("/openapi.json").json()
    assert {"/health", "/predict"} <= set(schema["paths"])
    tx = schema["components"]["schemas"]["Transaction"]
    assert set(tx["required"]) == set(EXPECTED_FEATURES)
    assert tx["additionalProperties"] is False
    assert "uncalibrated" in json.dumps(schema).lower()


def test_starts_and_predicts_without_the_csv_files(work):
    for name in ("development.csv", "test.csv"):
        (work / "splits" / name).unlink()
    with TestClient(create_app(work / "evaluation", meta(work))) as c:
        assert c.get("/health").json()["provenance_checked_against_reservation"]
        assert c.post("/predict", json=transaction_from_zero()).status_code == 200


def transaction_from_zero():
    return {name: 0.0 for name in EXPECTED_FEATURES}


def test_starts_without_the_reservation_manifest_and_says_so(work):
    meta(work).unlink()
    with TestClient(create_app(work / "evaluation", meta(work))) as c:
        health = c.get("/health").json()
        assert health["provenance_checked_against_reservation"] is False
        assert c.post("/predict", json=transaction_from_zero()).status_code == 200


def test_rejects_a_reservation_that_does_not_match_the_pipeline(work):
    data = json.loads(meta(work).read_text())
    data["test"]["sha256"] = "0" * 64
    meta(work).write_text(json.dumps(data))
    with pytest.raises(ApiStartupError, match="reservation"):
        create_app(work / "evaluation", meta(work))


def tamper_pipeline(ev):
    with (ev / "pipeline.joblib").open("ab") as fh:
        fh.write(b"x")


def tamper_threshold_report(ev):
    path = ev / "threshold_selection.json"
    path.write_text(path.read_text().replace("0.", "0.0", 1))


def tamper_manifest_threshold(ev):
    path = ev / "evaluation_manifest.json"
    data = json.loads(path.read_text())
    data["threshold"]["value"] = 0.123
    path.write_text(json.dumps(data))


def remove_manifest(ev):
    (ev / "evaluation_manifest.json").unlink()


def remove_pipeline(ev):
    (ev / "pipeline.joblib").unlink()


def corrupt_manifest(ev):
    (ev / "evaluation_manifest.json").write_text("{not json")


def remove_candidate(ev):
    path = ev / "evaluation_manifest.json"
    data = json.loads(path.read_text())
    del data["selected_candidate"]
    path.write_text(json.dumps(data))


def rename_candidate(ev):
    path = ev / "evaluation_manifest.json"
    data = json.loads(path.read_text())
    data["selected_candidate"] = "rf_max_depth_16"
    path.write_text(json.dumps(data))


def invalid_candidate(ev):
    path = ev / "evaluation_manifest.json"
    data = json.loads(path.read_text())
    data["selected_candidate"] = "../x y"
    path.write_text(json.dumps(data))


def non_string_candidate(ev):
    path = ev / "evaluation_manifest.json"
    data = json.loads(path.read_text())
    data["selected_candidate"] = 7
    path.write_text(json.dumps(data))


TAMPERS = [
    remove_candidate,
    rename_candidate,
    invalid_candidate,
    non_string_candidate,
    tamper_pipeline,
    tamper_threshold_report,
    tamper_manifest_threshold,
    remove_manifest,
    remove_pipeline,
    corrupt_manifest,
]


@pytest.mark.parametrize("tamper", TAMPERS, ids=lambda f: f.__name__)
def test_modified_or_missing_artifacts_stop_the_start(work, tamper):
    tamper(work / "evaluation")
    with pytest.raises(ApiStartupError, match="cannot start"):
        create_app(work / "evaluation", meta(work))


def test_cli_refuses_modified_artifacts_with_a_clear_message(work):
    tamper_pipeline(work / "evaluation")
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "fraudlens.api",
            "--model-dir",
            str(work / "evaluation"),
            "--reservation-manifest",
            str(meta(work)),
        ],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 1
    assert "cannot start" in r.stderr and "modified" in r.stderr
    assert "Traceback" not in r.stderr


def test_cli_rejects_a_bad_port(work):
    r = subprocess.run(
        [sys.executable, "-m", "fraudlens.api", "--port", "0"],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 1 and "--port" in r.stderr


@pytest.mark.parametrize(
    "tamper", [remove_candidate, rename_candidate], ids=lambda f: f.__name__
)
def test_cli_rejects_a_wrong_model_identity_and_leaves_the_originals(
    tree, work, tamper
):
    before = {
        p: p.read_bytes()
        for p in sorted((tree / "evaluation").rglob("*"))
        if p.is_file()
    }
    tamper(work / "evaluation")
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "fraudlens.api",
            "--model-dir",
            str(work / "evaluation"),
            "--reservation-manifest",
            str(meta(work)),
        ],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 1
    assert "selected_candidate" in r.stderr or "names the model" in r.stderr
    assert "Traceback" not in r.stderr
    after = {
        p: p.read_bytes()
        for p in sorted((tree / "evaluation").rglob("*"))
        if p.is_file()
    }
    assert before == after


def test_openapi_describes_the_score_as_the_averaged_predict_proba(client):
    text = json.dumps(client.get("/openapi.json").json()).lower()
    assert "average of the trees" in text and "uncalibrated" in text
    assert "vote" not in text


def test_identity_check_keeps_the_start_without_csv(work):
    for name in ("development.csv", "test.csv"):
        (work / "splits" / name).unlink()
    meta(work).unlink()
    with TestClient(create_app(work / "evaluation", meta(work))) as c:
        assert c.get("/health").json()["model_loaded"] is True
