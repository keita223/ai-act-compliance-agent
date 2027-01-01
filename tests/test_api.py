"""Tests for the HTTP API, with a fake graph: no model, no index, no LLM."""

import pytest
from fastapi.testclient import TestClient

from ai_act_agent.api import UNAVAILABLE, app, get_limits, load_graph
from ai_act_agent.disclaimer import LEGAL_DISCLAIMER
from ai_act_agent.limits import DemoLimits
from ai_act_agent.llm import AllProvidersFailedError, LLMResponse
from ai_act_agent.writer import Report, Writing

DESCRIPTION = "Our HR software ranks job applicants' CVs for recruiters."
SECRET = "GEMINI 503 at https://internal.example/v1?key=xyz"


def fake_state(request: dict) -> dict:
    """What the real graph returns, reduced to what the API reads."""
    report = Report(
        risk_level="high_risk",
        transparency_obligations=False,
        role=request["role"],
        summary="Two gaps to close.",
        actions=[],
        questions=[],
        covered=[],
        not_applicable=[],
    )
    call = LLMResponse("{}", "gemini", "model-a", 400, 80, 2.5)
    return {**request, "writing": Writing(report=report, attempts=[call])}


class FakeGraph:
    """Records what it receives; fails with `error` if one is given."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.received: list[dict] = []

    def invoke(self, request: dict) -> dict:
        self.received.append(request)
        if self.error:
            raise self.error
        return fake_state(request)


@pytest.fixture
def graph() -> FakeGraph:
    return FakeGraph()


@pytest.fixture
def limits() -> DemoLimits:
    return DemoLimits(per_ip_per_hour=3, per_day=100, max_concurrent=1)


@pytest.fixture
def client(graph, limits):
    # Set BEFORE entering TestClient: lifespan dependencies resolve at startup.
    app.dependency_overrides[load_graph] = lambda: graph
    app.dependency_overrides[get_limits] = lambda: limits
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_audit_returns_the_contract(client) -> None:
    response = client.post("/audit", json={"description": DESCRIPTION})
    assert response.status_code == 200
    body = response.json()
    assert body["report"]["risk_level"] == "high_risk"
    assert body["report"]["role"] == "deployer"  # default role
    assert "Two gaps to close." in body["markdown"]
    assert body["usage"] == {
        "write": {
            "calls": 1,
            "input_tokens": 400,
            "output_tokens": 80,
            "latency_s": 2.5,
        }
    }
    assert body["disclaimer"] == LEGAL_DISCLAIMER
    assert body["report"]["disclaimer"] == LEGAL_DISCLAIMER


def test_the_graph_receives_the_cleaned_request(client, graph) -> None:
    client.post(
        "/audit",
        json={
            "description": f"  {DESCRIPTION}\n",
            "role": "provider",
            "measures": " Human review. ",
        },
    )
    assert graph.received == [
        {"description": DESCRIPTION, "role": "provider", "measures": "Human review."}
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {},  # no description
        {"description": "Too short."},
        {"description": " " * 50},  # only spaces: empty once stripped
        {"description": "x" * 4001},
        {"description": DESCRIPTION, "role": "importer"},
        {"description": DESCRIPTION, "measures": "x" * 4001},
    ],
)
def test_invalid_requests_are_rejected(client, graph, payload) -> None:
    assert client.post("/audit", json=payload).status_code == 422
    assert graph.received == []  # no LLM call for an invalid request


@pytest.mark.parametrize("graph", [FakeGraph(AllProvidersFailedError(SECRET))])
def test_llm_failure_is_a_503_without_details(client) -> None:
    response = client.post("/audit", json={"description": DESCRIPTION})
    assert response.status_code == 503
    assert response.json() == {"detail": UNAVAILABLE}
    assert "internal.example" not in response.text


# --- demo limits -------------------------------------------------------------


def audit(client):
    return client.post("/audit", json={"description": DESCRIPTION})


def test_fourth_audit_of_an_ip_is_a_429(client) -> None:
    assert [audit(client).status_code for _ in range(3)] == [200, 200, 200]
    response = audit(client)
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0
    assert "audits per hour" in response.json()["detail"]


def test_invalid_requests_use_no_quota(client) -> None:
    for _ in range(5):
        assert client.post("/audit", json={"description": "short"}).status_code == 422
    assert audit(client).status_code == 200


def test_health_is_never_limited(client) -> None:
    for _ in range(4):
        audit(client)
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("graph", [FakeGraph(AllProvidersFailedError(SECRET))])
def test_a_failed_audit_gives_its_place_back(client, limits) -> None:
    assert audit(client).status_code == 503
    assert limits.try_start() is True  # max_concurrent=1: the place is free


def test_busy_demo_is_a_503_and_uses_no_quota(client, limits) -> None:
    assert limits.try_start()  # another audit is running (max_concurrent=1)
    response = audit(client)
    assert response.status_code == 503
    assert response.headers["retry-after"] == "60"
    assert limits.per_ip.events == {}  # no quota used
    limits.finish()
    assert audit(client).status_code == 200
