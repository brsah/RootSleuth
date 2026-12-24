"""HTTP API with fake services and an in-memory store."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from copilot.api import accounts as accounts_module
from copilot.api.accounts import Accounts, SignInLimit
from copilot.api.app import create_app
from copilot.api.audit import ACCOUNT_ACTIONS, AuditEvent, read
from copilot.api.store import (
    AlreadyReviewed,
    AlreadyRunning,
    Decision,
    Investigation,
    Review,
    Run,
    SavedAlert,
)
from copilot.config import Settings
from copilot.scenarios.format import PastIncident
from copilot.services import Services
from copilot.state import Alert, Hypothesis, Outcome, Report, RunStats, Setup
from copilot.ui.client import ApiClient, SignedOut, parse_sse
from copilot.vector.models import Base

LIVE = {"title": "t", "service": "checkout", "starts_at": "2026-09-01T12:00:00Z"}
STARTED = datetime(2026, 9, 1, 12, tzinfo=UTC)
PASSWORD = "a-long-test-password"
DEMO_PASSWORD = "public-demo-password"


class MemoryStore:
    def __init__(self, alert: Alert) -> None:
        self.saved = {1001: SavedAlert(1001, alert, "syn-001")}
        self.items: dict[str, Investigation] = {}
        self.reviews: list[tuple[str, str, str, str]] = []

    def add_alert(self, alert: Alert, created_by: str) -> int:
        number = max(self.saved) + 1
        self.saved[number] = SavedAlert(number, alert, created_by=created_by)
        return number

    def alerts(self) -> list[SavedAlert]:
        return list(self.saved.values())

    def alert(self, alert_id: int) -> SavedAlert | None:
        return self.saved.get(alert_id)

    def investigations(self, alert_id: int) -> list[Investigation]:
        return [item for item in self.items.values() if item.alert_id == alert_id]

    def runs(self) -> list[Run]:
        return [
            Run(
                item.id,
                item.alert_id,
                item.alert,
                item.status,
                item.started_by,
                STARTED,
                outcome=item.report.outcome if item.report else None,
                summary=item.report.summary if item.report else None,
                cause=next(iter(item.report.hypotheses), None) if item.report else None,
                stats=item.report.stats if item.report else None,
                review=item.review,
            )
            for item in self.items.values()
        ]

    def audit(self, *, include_accounts: bool) -> list[AuditEvent]:
        events = [AuditEvent(STARTED, "asha", "alert_added", "AL-1001", "t")]
        if include_accounts:
            events.append(AuditEvent(STARTED, "asha", "signed_in", None, None))
        return events

    def create(self, incident_id: str, saved: SavedAlert, started_by: str) -> None:
        if any(item.status == "running" for item in self.investigations(saved.id)):
            raise AlreadyRunning
        self.items[incident_id] = Investigation(
            incident_id, "running", saved.alert, alert_id=saved.id, started_by=started_by
        )

    def finish(self, incident_id: str, report: Report | None, error: str | None) -> None:
        status: Any = "done" if report else "failed"
        self.items[incident_id] = replace(
            self.items[incident_id], status=status, report=report, error=error
        )

    def get(self, incident_id: str) -> Investigation | None:
        return self.items.get(incident_id)

    def review(
        self,
        incident_id: str,
        decision: Decision,
        reason: str,
        hypothesis: Hypothesis | None,
        reviewed_by: str,
    ) -> None:
        if self.items[incident_id].status != "done":
            raise AlreadyReviewed
        status: Any = f"{decision}ed"
        review = Review(decision, reason, reviewed_by, STARTED)
        self.items[incident_id] = replace(self.items[incident_id], status=status, review=review)
        self.reviews.append((incident_id, decision, reason, reviewed_by))

    def fail_interrupted(self) -> int:
        return 0


class FakeServices:
    def __init__(self, alert: Alert, hypotheses: list[Hypothesis]) -> None:
        self.settings = Settings(llm_provider="offline", demo_password=DEMO_PASSWORD)
        self.topology = SimpleNamespace(names=["checkout", "payment"])
        self.alert = alert
        self.hypotheses = hypotheses
        self.saved: list[PastIncident] = []
        self.error: Exception | None = None
        self.problems: list[str] = []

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


@pytest.fixture(autouse=True)
def fast_passwords(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(accounts_module.SCRYPT, "n", 2)


@pytest.fixture
def store(alert: Alert) -> MemoryStore:
    return MemoryStore(alert)


@pytest.fixture
def accounts() -> Accounts:
    """The real account code, on a database in memory."""
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    tables = [Base.metadata.tables[name] for name in ("users", "sessions", "audit_events")]
    Base.metadata.create_all(engine, tables=tables)
    accounts = Accounts(engine)
    accounts.save("asha", PASSWORD, "user")
    return accounts


@pytest.fixture
def visitor(services: FakeServices, store: MemoryStore, accounts: Accounts) -> Iterator[TestClient]:
    """Not signed in."""
    with TestClient(create_app(cast(Services, services), store, accounts)) as test_client:
        yield test_client


def sign_in(client: TestClient, username: str, password: str) -> dict[str, str]:
    response = client.post("/login", json={"username": username, "password": password})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


@pytest.fixture
def client(visitor: TestClient) -> TestClient:
    """Signed in with an account that can write."""
    visitor.headers.update(sign_in(visitor, "asha", PASSWORD))
    return visitor


def start(client: TestClient, alert_id: str = "AL-1001", **extra: Any) -> str:
    response = client.post("/incidents", json={"alert_id": alert_id, **extra})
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


def test_run_from_alert_to_report(client: TestClient) -> None:
    item = finished(client, start(client, setup="single"))
    assert (item["status"], item["report"]["summary"]) == ("done", "done")
    assert (item["report"]["setup"], item["started_by"]) == ("single", "asha")
    detail = client.get("/alerts/AL-1001").json()
    assert [one["id"] for one in detail["investigations"]] == [item["id"]]


def test_a_new_alert_is_saved_and_can_be_investigated(client: TestClient) -> None:
    added = client.post("/alerts", json=LIVE)
    assert added.status_code == 201
    assert (added.json()["id"], added.json()["source"]) == ("AL-1002", "live")
    assert added.json()["created_by"] == "asha"
    assert [item["id"] for item in client.get("/alerts").json()] == ["AL-1001", "AL-1002"]
    assert finished(client, start(client, "AL-1002"))["status"] == "done"
    assert client.post("/alerts", json={**LIVE, "service": "nope"}).status_code == 422
    assert client.post("/alerts", json={**LIVE, "starts_at": "2026-09-01"}).status_code == 422


def test_one_investigation_per_alert_at_a_time(client: TestClient, store: MemoryStore) -> None:
    store.create("busy", store.saved[1001], "asha")
    response = client.post("/incidents", json={"alert_id": "AL-1001"})
    assert response.status_code == 409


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
    alert = store.items["old"].alert
    store.items["cut"] = Investigation("cut", "failed", alert, error="stopped")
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
    alert_id = client.post("/alerts", json=LIVE).json()["id"]
    report = finished(client, start(client, alert_id))["report"]
    assert report["partial"] is True
    assert report["gaps"][0]["source"] == "ingestion"


@pytest.mark.parametrize(
    "body",
    [{}, {"alert_id": "AL-1001", "setup": "nope"}, {"alert_id": "AL-1001", "extra": 1}],
)
def test_bad_requests_are_rejected(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/incidents", json=body).status_code == 422


@pytest.mark.parametrize("alert_id", ["AL-9999", "1001", "al-1001", "AL-", "AL-1001x", "AL-٣"])
def test_unknown_alerts_give_404(client: TestClient, alert_id: str) -> None:
    assert client.post("/incidents", json={"alert_id": alert_id}).status_code == 404
    assert client.get(f"/alerts/{alert_id}").status_code == 404


def test_unknown_investigations_give_404(client: TestClient) -> None:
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
    assert store.reviews == [(incident_id, "reject", "wrong service", "asha")]
    assert services.saved == []


def test_review_rules(client: TestClient, services: FakeServices, store: MemoryStore) -> None:
    services.hypotheses = []
    incident_id = start(client)
    finished(client, incident_id)
    url = f"/incidents/{incident_id}/review"
    assert client.post(url, json={"decision": "accept", "reason": ""}).status_code == 422
    assert client.post(url, json={"decision": "accept", "reason": "r"}).status_code == 422
    assert client.post(url, json={"decision": "reject", "reason": "r"}).status_code == 200
    store.create("busy", store.saved[1001], "asha")
    busy = client.post("/incidents/busy/review", json={"decision": "reject", "reason": "r"})
    assert busy.status_code == 409


def test_health_reports_broken_databases(visitor: TestClient) -> None:
    states = visitor.get("/health").json()
    assert set(states) == {"postgres", "neo4j"}
    assert all(state.startswith("unavailable") for state in states.values())


def test_ui_client_reads_errors() -> None:
    import httpx

    transport = httpx.MockTransport(lambda _: httpx.Response(409, json={"detail": "Already done"}))
    with pytest.raises(RuntimeError, match="Already done"):
        ApiClient("http://test", transport=transport).review("i", "accept", "r", 0)


def test_an_id_from_the_address_cannot_reach_another_path() -> None:
    paths: list[bytes] = []

    def answer(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.raw_path)
        return httpx.Response(404, json={"detail": "No such alert"})

    api = ApiClient("http://api", transport=httpx.MockTransport(answer))
    with pytest.raises(RuntimeError, match="No such alert"):
        api.alert("../login?x=1")
    assert paths == [b"/alerts/..%2Flogin%3Fx%3D1"]


# --- Accounts and roles -------------------------------------------------------------

OPEN = {("GET", "/health"), ("GET", "/login"), ("POST", "/login")}
READING = {
    ("POST", "/logout"),
    ("GET", "/services"),
    ("GET", "/alerts"),
    ("GET", "/alerts/{alert_id}"),
    ("GET", "/incidents"),
    ("GET", "/topology"),
    ("GET", "/knowledge"),
    ("GET", "/audit"),
    ("GET", "/incidents/{incident_id}"),
    ("GET", "/incidents/{incident_id}/stream"),
}
WRITING = {
    ("POST", "/alerts"): LIVE,
    ("POST", "/incidents"): {"alert_id": "AL-1001"},
    ("POST", "/incidents/{incident_id}/review"): {"decision": "accept", "reason": "r"},
}


def test_every_address_has_a_known_access_rule() -> None:
    """A new endpoint fails here until someone decides who may use it."""
    routes = [route for route in create_app().routes if isinstance(route, APIRoute)]
    found = {(method, route.path) for route in routes for method in route.methods}
    assert found == OPEN | READING | set(WRITING)


@pytest.mark.parametrize(("method", "path"), sorted(READING | set(WRITING)))
def test_everything_needs_a_sign_in(visitor: TestClient, method: str, path: str) -> None:
    body = WRITING.get((method, path))
    for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic x"}):
        assert visitor.request(method, path, json=body, headers=headers).status_code == 401


@pytest.mark.parametrize(("method", "path"), sorted(WRITING))
def test_the_demo_account_can_only_read(
    visitor: TestClient, store: MemoryStore, method: str, path: str
) -> None:
    demo = visitor.get("/login").json()["demo"]
    assert demo == {"username": "demo", "password": DEMO_PASSWORD}
    headers = sign_in(visitor, **demo)
    assert visitor.get("/alerts", headers=headers).json()[0]["id"] == "AL-1001"
    assert visitor.get("/alerts/AL-1001", headers=headers).status_code == 200
    body = WRITING[(method, path)]
    assert visitor.request(method, path, json=body, headers=headers).status_code == 403
    assert (len(store.saved), store.items, store.reviews) == (1, {}, [])


def test_no_demo_password_means_no_demo_account(
    services: FakeServices, store: MemoryStore, accounts: Accounts
) -> None:
    accounts.set_demo(DEMO_PASSWORD)
    services.settings = Settings(llm_provider="offline")
    with TestClient(create_app(cast(Services, services), store, accounts)) as http:
        assert http.get("/login").json() == {"demo": None}
        body = {"username": "demo", "password": DEMO_PASSWORD}
        assert http.post("/login", json=body).status_code == 401


def test_signing_out_ends_the_session(visitor: TestClient) -> None:
    headers = sign_in(visitor, " Asha ", PASSWORD)  # names ignore case and spaces
    assert visitor.post("/logout", headers=headers).status_code == 204
    assert visitor.get("/alerts", headers=headers).status_code == 401


def test_password_guessing_is_slowed_down(visitor: TestClient) -> None:
    def attempt(password: str, address: str) -> int:
        body = {"username": "asha", "password": password}
        headers = {"X-Forwarded-For": address}
        return visitor.post("/login", json=body, headers=headers).status_code

    assert [attempt("wrong", "1.1.1.1") for _ in range(11)] == [401] * 10 + [429]
    assert attempt(PASSWORD, "1.1.1.1") == 429
    assert attempt(PASSWORD, "2.2.2.2") == 200  # the real owner is not locked out


def test_the_limit_forgets_old_failures() -> None:
    limit = SignInLimit(tries=1, window_s=0)
    limit.failed("a", "b")
    assert not limit.blocked("a", "b")


def test_accounts(accounts: Accounts) -> None:
    found = accounts.sign_in("asha", PASSWORD)
    assert found is not None
    token, user = found
    assert (user.username, user.role) == ("asha", "user")
    assert accounts.user(token) == user
    assert accounts.sign_in("asha", "wrong") is None
    assert accounts.sign_in("nobody", PASSWORD) is None
    accounts.save("asha", "another-long-password", "user")
    assert accounts.user(token) is None  # a new password signs out everywhere
    assert accounts.sign_in("asha", PASSWORD) is None
    for name, password in (("asha", "short"), ("A b", PASSWORD), ("", PASSWORD)):
        with pytest.raises(ValueError, match=r"at least|Use 2"):
            accounts.save(name, password, "user")


def test_sessions_expire(accounts: Accounts, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("copilot.api.accounts.SESSION_LENGTH", timedelta(seconds=-1))
    found = accounts.sign_in("asha", PASSWORD)
    assert found is not None
    assert accounts.user(found[0]) is None


def test_the_page_notices_an_ended_session() -> None:
    api = ApiClient(
        "http://api", transport=httpx.MockTransport(lambda _: httpx.Response(401, json={}))
    )
    with pytest.raises(SignedOut):
        api.alerts()
    with pytest.raises(RuntimeError) as error:
        api.sign_in("a", "b")
    assert not isinstance(error.value, SignedOut)


# --- Lists and background information -------------------------------------------------


def test_the_list_of_investigations(client: TestClient) -> None:
    incident_id = start(client)
    finished(client, incident_id)
    body = {"decision": "reject", "reason": "wrong service"}
    assert client.post(f"/incidents/{incident_id}/review", json=body).status_code == 200
    run = client.get("/incidents").json()[0]
    assert (run["id"], run["alert_id"], run["status"]) == (incident_id, "AL-1001", "rejected")
    assert (run["started_by"], run["summary"]) == ("asha", "done")
    assert run["review"]["reason"] == "wrong service"
    assert client.get(f"/incidents/{incident_id}").json()["review"]["reviewed_by"] == "asha"


def test_the_audit_trail_records_sign_ins_without_addresses(
    visitor: TestClient, accounts: Accounts
) -> None:
    address = {"X-Forwarded-For": "203.0.113.7"}
    wrong = {"username": "asha", "password": "wrong"}
    assert visitor.post("/login", json=wrong, headers=address).status_code == 401
    # The name of an unknown account could be a password typed in the wrong field.
    unknown = {"username": "my-secret", "password": "x"}
    assert visitor.post("/login", json=unknown, headers=address).status_code == 401
    visitor.post("/logout", headers=sign_in(visitor, "asha", PASSWORD))
    events = read(accounts._engine, include_accounts=True)
    assert [event.action for event in reversed(events)] == [
        "account_saved",
        "sign_in_failed",
        "signed_in",
        "signed_out",
    ]
    assert "203.0.113.7" not in str(events)
    assert "my-secret" not in str(events)
    assert read(accounts._engine, include_accounts=False) == []


def test_the_demo_account_does_not_see_sign_ins(client: TestClient) -> None:
    mine = {event["action"] for event in client.get("/audit").json()}
    assert mine == {"alert_added", "signed_in"}
    headers = sign_in(client, "demo", DEMO_PASSWORD)
    public = {event["action"] for event in client.get("/audit", headers=headers).json()}
    assert public == {"alert_added"}
    assert not public & set(ACCOUNT_ACTIONS)


def test_a_missing_graph_database_is_explained(client: TestClient) -> None:
    response = client.get("/topology")
    assert response.status_code == 503
    assert response.json() == {"detail": "The service map is not available now"}


def test_knowledge_rejects_bad_searches(client: TestClient) -> None:
    assert client.get("/knowledge", params={"kind": "logs"}).status_code == 422
    assert client.get("/knowledge", params={"query": "x" * 201}).status_code == 422
