"""HTTP API with fake services and an in-memory store."""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient

from copilot.api.app import create_app
from copilot.api.store import AlreadyReviewed, Decision, Investigation
from copilot.config import Settings
from copilot.scenarios.format import PastIncident
from copilot.scenarios.loader import ScenarioNotFound
from copilot.services import Services
from copilot.state import Alert, Hypothesis, Outcome, Report, RunStats, Setup
from copilot.ui.client import ApiClient, parse_sse

LIVE = {"alert": {"title": "t", "service": "checkout", "starts_at": "2026-09-01T12:00:00Z"}}


class MemoryStore:
    def __init__(self) -> None:
        self.items: dict[str, Investigation] = {}
        self.reviews: list[tuple[str, str, str]] = []

    def create(self, incident_id: str, alert: Alert) -> None:
        self.items[incident_id] = Investigation(incident_id, "running", alert)

    def finish(self, incident_id: str, report: Report | None, error: str | None) -> None:
        status: Any = "done" if report else "failed"
        alert = self.items[incident_id].alert
        self.items[incident_id] = Investigation(incident_id, status, alert, report, error)

    def get(self, incident_id: str) -> Investigation | None:
        return self.items.get(incident_id)

    def recent(self, limit: int) -> list[Investigation]:
        return list(self.items.values())[:limit]

    def started_since(self, moment: datetime) -> int:
        return len(self.items)

    def review(
        self, incident_id: str, decision: Decision, reason: str, hypothesis: Hypothesis | None
    ) -> None:
        item = self.items[incident_id]
        if item.status != "done":
            raise AlreadyReviewed
        status: Any = f"{decision}ed"
        self.items[incident_id] = Investigation(incident_id, status, item.alert, item.report)
        self.reviews.append((incident_id, decision, reason))

    def fail_interrupted(self) -> int:
        return 0


class FakeServices:
    def __init__(self, alert: Alert, hypotheses: list[Hypothesis]) -> None:
        self.settings = Settings(llm_provider="offline")
        self.alert = alert
        self.hypotheses = hypotheses
        self.saved: list[PastIncident] = []
        self.error: Exception | None = None
        self.problems: list[str] = []

    def scenario_alert(self, scenario: str) -> Alert:
        if scenario != "syn-001":
            raise ScenarioNotFound("No scenario named that")
        return self.alert

    def scenario_context(self, scenario: str) -> str:
        return scenario

    def live_context(self, incident_id: str, alert: Alert) -> str:
        return "live"

    def ingest_live(self, incident_id: str, alert: Alert) -> list[str]:
        return self.problems

    async def run(
        self, incident_id: str, alert: Alert, context: str, setup: Setup, emit: Any
    ) -> Report:
        emit("plan", {"plan": f"use {context}"})
        emit("agent_started", {"agent": "logs", "step": 1})
        if self.error:
            raise self.error
        return Report(
            incident_id=incident_id,
            setup=setup,
            alert=alert,
            outcome=Outcome.ROOT_CAUSE_FOUND if self.hypotheses else Outcome.INCONCLUSIVE,
            summary="done",
            hypotheses=self.hypotheses,
            evidence=[],
            gaps=[],
            stats=RunStats(),
        )

    def add_past_incident(self, incident: PastIncident) -> None:
        self.saved.append(incident)

    def close(self) -> None:
        pass


@pytest.fixture
def services(alert: Alert, hypothesis: Hypothesis) -> FakeServices:
    return FakeServices(alert, [hypothesis])


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def client(services: FakeServices, store: MemoryStore) -> Iterator[TestClient]:
    with TestClient(create_app(cast(Services, services), store)) as test_client:
        yield test_client


def start(client: TestClient, body: dict[str, Any] | None = None) -> str:
    response = client.post("/incidents", json=body or {"scenario": "syn-001"})
    assert response.status_code == 202
    incident_id: str = response.json()["id"]
    return incident_id


def finished(client: TestClient, incident_id: str) -> dict[str, Any]:
    for _ in range(200):
        item: dict[str, Any] = client.get(f"/incidents/{incident_id}").json()
        if item["status"] != "running":
            return item
        time.sleep(0.01)
    raise AssertionError("the investigation did not finish")


def events(client: TestClient, incident_id: str) -> list[tuple[str, dict[str, Any]]]:
    response = client.get(f"/incidents/{incident_id}/stream")
    assert response.headers["content-type"].startswith("text/event-stream")
    return list(parse_sse(response.text.splitlines()))


@pytest.mark.parametrize("body", [LIVE, {"scenario": "syn-001", "setup": "single"}])
def test_run_from_alert_to_report(client: TestClient, body: dict[str, Any]) -> None:
    incident_id = start(client, body)
    item = finished(client, incident_id)
    assert (item["status"], item["report"]["summary"]) == ("done", "done")
    assert item["report"]["setup"] == body.get("setup", "multi")


def test_stream_sends_progress_in_order_and_ends(client: TestClient) -> None:
    incident_id = start(client)
    names = [name for name, _ in events(client, incident_id)]
    assert names == ["plan", "agent_started", "report"]
    assert [name for name, _ in events(client, incident_id)] == names  # can be read again


def test_stream_works_after_a_restart(client: TestClient, store: MemoryStore) -> None:
    incident_id = start(client)
    finished(client, incident_id)
    store.items["old"] = store.items[incident_id]
    assert [name for name, _ in events(client, "old")] == ["report"]
    store.items["cut"] = Investigation("cut", "failed", store.items["old"].alert, error="stopped")
    assert events(client, "cut") == [("failed", {"message": "stopped"})]


def test_a_crash_is_reported_without_details(client: TestClient, services: FakeServices) -> None:
    services.error = RuntimeError("password=secret")
    incident_id = start(client)
    item = finished(client, incident_id)
    assert item["status"] == "failed"
    assert "RuntimeError" in item["error"]
    assert "secret" not in str(events(client, incident_id)) + item["error"]


def test_missing_live_data_is_a_gap(client: TestClient, services: FakeServices) -> None:
    services.problems = ["logs could not be loaded (ConnectError)"]
    report = finished(client, start(client, LIVE))["report"]
    assert report["partial"] is True
    assert report["gaps"][0]["source"] == "ingestion"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {**LIVE, "scenario": "syn-001"},
        {"alert": {"title": "t", "service": "s", "starts_at": "2026-09-01T12:00:00"}},
        {"scenario": "syn-001", "setup": "nope"},
        {"scenario": "syn-001", "extra": 1},
    ],
)
def test_bad_requests_are_rejected(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/incidents", json=body).status_code == 422


def test_unknown_things_give_404(client: TestClient) -> None:
    assert client.post("/incidents", json={"scenario": "nope"}).status_code == 404
    assert client.get("/incidents/nope").status_code == 404
    assert client.get("/incidents/nope/stream").status_code == 404
    body = {"decision": "accept", "reason": "r"}
    assert client.post("/incidents/nope/review", json=body).status_code == 404


def test_accepting_saves_a_past_incident(client: TestClient, services: FakeServices) -> None:
    incident_id = start(client)
    finished(client, incident_id)
    body = {"decision": "accept", "reason": "confirmed"}
    response = client.post(f"/incidents/{incident_id}/review", json=body)
    assert response.json()["status"] == "accepted"
    saved = services.saved[0]
    assert (saved.id, saved.service, saved.fault_type) == (incident_id, "payment", "bad_deployment")
    assert client.post(f"/incidents/{incident_id}/review", json=body).status_code == 409


def test_rejecting_keeps_the_reason_but_teaches_nothing(
    client: TestClient, services: FakeServices, store: MemoryStore
) -> None:
    incident_id = start(client)
    finished(client, incident_id)
    body = {"decision": "reject", "reason": "wrong service"}
    assert client.post(f"/incidents/{incident_id}/review", json=body).status_code == 200
    assert store.reviews == [(incident_id, "reject", "wrong service")]
    assert services.saved == []


def test_review_rules(client: TestClient, services: FakeServices, store: MemoryStore) -> None:
    services.hypotheses = []
    incident_id = start(client)
    finished(client, incident_id)
    url = f"/incidents/{incident_id}/review"
    assert client.post(url, json={"decision": "accept", "reason": ""}).status_code == 422
    assert client.post(url, json={"decision": "accept", "reason": "r"}).status_code == 422
    assert client.post(url, json={"decision": "reject", "reason": "r"}).status_code == 200
    store.create("busy", services.alert)
    busy = client.post("/incidents/busy/review", json={"decision": "reject", "reason": "r"})
    assert busy.status_code == 409


def test_lists(client: TestClient) -> None:
    incident_id = start(client)
    assert [item["id"] for item in client.get("/incidents").json()] == [incident_id]
    assert client.get("/incidents?limit=0").status_code == 422
    assert "syn-001" in client.get("/scenarios").json()


def test_health_reports_broken_databases(client: TestClient) -> None:
    states = client.get("/health").json()
    assert set(states) == {"postgres", "neo4j"}
    assert all(state.startswith("unavailable") for state in states.values())


def test_ui_client_reads_errors() -> None:
    import httpx

    transport = httpx.MockTransport(lambda _: httpx.Response(409, json={"detail": "Already done"}))
    with pytest.raises(RuntimeError, match="Already done"):
        ApiClient("http://test", transport).review("i", "accept", "r", 0)


# --- Public demo ------------------------------------------------------------------


@pytest.fixture
def public(services: FakeServices, client: TestClient) -> TestClient:
    services.settings = services.settings.model_copy(update={"demo_daily_limit": 2})
    return client


def test_a_private_server_has_no_demo_limits(client: TestClient) -> None:
    assert client.get("/demo").json() == {"enabled": False, "left": 0}
    for _ in range(3):
        start(client)


def test_public_demo_stops_at_the_daily_limit(public: TestClient) -> None:
    assert public.get("/demo").json() == {"enabled": True, "left": 2}

    def send(_: int) -> int:
        return public.post("/incidents", json={"scenario": "syn-001"}).status_code

    with ThreadPoolExecutor(5) as pool:  # visitors who click at the same moment
        assert sorted(pool.map(send, range(5))) == [202, 202, 429, 429, 429]
    assert public.get("/demo").json()["left"] == 0


def test_public_demo_refuses_visitor_text(public: TestClient, services: FakeServices) -> None:
    assert public.post("/incidents", json=LIVE).status_code == 403
    incident_id = start(public)
    assert finished(public, incident_id)["status"] == "done"
    review = {"decision": "accept", "reason": "looks right"}
    assert public.post(f"/incidents/{incident_id}/review", json=review).status_code == 403
    assert services.saved == []


def test_an_id_from_the_address_cannot_reach_another_path() -> None:
    paths: list[bytes] = []

    def answer(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.raw_path)
        return httpx.Response(404, json={"detail": "No such incident"})

    api = ApiClient("http://api", httpx.MockTransport(answer))
    with pytest.raises(RuntimeError, match="No such incident"):
        api.get("../demo?x=1")
    assert paths == [b"/incidents/..%2Fdemo%3Fx%3D1"]
