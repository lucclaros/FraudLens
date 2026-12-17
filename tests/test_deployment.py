"""Stage 12: static checks of the Docker, Compose and CI files (no engine needed)."""

import re
from pathlib import Path

import pytest
import yaml

from fraudlens import api
from fraudlens import dashboard_client as client

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def pins(name):
    lines = read(name).splitlines()
    return dict(
        line.lower().split("==") for line in lines if re.match(r"^[\w.-]+==", line)
    )


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load(read("compose.yaml"))


def test_services_are_separate_and_published_on_loopback_only(compose):
    services = compose["services"]
    assert set(services) == {"api", "dashboard"}
    assert services["api"]["ports"] == ["127.0.0.1:8000:8000"]
    assert services["dashboard"]["ports"] == ["127.0.0.1:8501:8501"]
    assert services["dashboard"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert services["dashboard"]["environment"]["FRAUDLENS_API_URL"] == (
        "http://api:8000"
    )
    for service in services.values():
        assert service["environment"]["FRAUDLENS_DEPLOYMENT"] == "compose"
        assert service["cap_drop"] == ["ALL"]


def test_every_mount_is_a_read_only_existing_path(compose):
    mounted = {}
    for name, service in compose["services"].items():
        for volume in service["volumes"]:
            assert volume["type"] == "bind" and volume["read_only"] is True
            assert volume["bind"]["create_host_path"] is False
            assert volume["target"] == "/app/" + volume["source"].removeprefix("./")
            mounted.setdefault(name, []).append(volume["source"])
    assert mounted["api"] == [
        "./artifacts/evaluation",
        "./data/splits/split_metadata.json",
    ]
    assert mounted["dashboard"] == [
        "./artifacts/evaluation/test_report.json",
        "./artifacts/explainability/explanation_report.json",
    ]
    assert not any(s.endswith(".csv") for paths in mounted.values() for s in paths)


def test_build_context_is_an_allow_list():
    rules = [
        line
        for line in read(".dockerignore").splitlines()
        if line and not line.startswith("#")
    ]
    assert rules[0] == "*"
    assert set(rules[1:]) == {
        "!requirements.txt",
        "!constraints.txt",
        "!.streamlit/config.toml",
        "!fraudlens/*.py",
    }


def test_image_is_python_312_unprivileged_and_copies_code_only():
    text = read("Dockerfile")
    assert re.search(
        r"^FROM python:3\.12\.0-\S+@sha256:[0-9a-f]{64}$", text, re.MULTILINE
    )
    assert re.search(r"^USER fraudlens$", text, re.MULTILINE)
    copied = [line.split()[1:-1] for line in text.splitlines() if "COPY " in line]
    assert [s for sources in copied for s in sources] == [
        "requirements.txt",
        "constraints.txt",
        ".streamlit/config.toml",
        "fraudlens/",
    ]
    assert "evaluation prepare" not in text and "fraudlens.training" not in text


def test_every_direct_dependency_is_fixed_by_the_constraints():
    constraints = pins("constraints.txt")
    for name in ("requirements.txt", "requirements-dev.txt"):
        direct = pins(name)
        assert direct and all(constraints[k] == v for k, v in direct.items()), name


def test_ci_runs_the_four_checks_without_data():
    workflow = yaml.safe_load(read(".github/workflows/ci.yml"))
    assert workflow["permissions"] == {"contents": "read"}
    steps = workflow["jobs"]["checks"]["steps"]
    commands = " ; ".join(s.get("run", "") for s in steps)
    for needed in (
        "requirements-dev.txt -c constraints.txt",
        "ruff check .",
        "ruff format --check .",
        "pip check",
        "pytest -rfE --tb=long",
    ):
        assert needed in commands
    assert any(s.get("if") == "failure()" for s in steps)
    assert workflow["jobs"]["checks"]["defaults"]["run"]["shell"] == "bash"


@pytest.mark.parametrize(
    ("mode", "host"), [(None, "127.0.0.1"), ("x", "127.0.0.1"), ("compose", "0.0.0.0")]
)
def test_api_binds_loopback_unless_compose(monkeypatch, mode, host):
    monkeypatch.delenv(api.DEPLOYMENT_ENV, raising=False)
    if mode:
        monkeypatch.setenv(api.DEPLOYMENT_ENV, mode)
    assert api.bind_host() == host


def test_service_name_is_accepted_only_in_compose_mode(monkeypatch):
    monkeypatch.setenv(client.API_URL_ENV, "http://api:8000")
    monkeypatch.delenv(client.DEPLOYMENT_ENV, raising=False)
    with pytest.raises(client.ApiError):
        client.api_url()
    monkeypatch.setenv(client.DEPLOYMENT_ENV, "compose")
    assert client.api_url() == "http://api:8000"
    for other in ("http://example.com:8000", "http://db:8000", "https://api:8000"):
        monkeypatch.setenv(client.API_URL_ENV, other)
        with pytest.raises(client.ApiError):
            client.api_url()
