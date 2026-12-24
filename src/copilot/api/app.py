"""FastAPI app (SPEC.md section 7).

Everything except `/health` and `/login` needs a session. The `demo` role can only read.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import Field
from sqlalchemy import text

from copilot.api.accounts import DEMO_USER, Accounts, Role, SignInLimit, User
from copilot.api.audit import Action
from copilot.api.runner import IncidentRunner
from copilot.api.store import (
    AlreadyReviewed,
    AlreadyRunning,
    Decision,
    Investigation,
    PostgresStore,
    Review,
    Run,
    SavedAlert,
    Status,
    Store,
)
from copilot.config import Settings, load_dotenv
from copilot.graph import queries
from copilot.obs import log, setup_logging
from copilot.services import Services
from copilot.state import Alert, FaultType, Outcome, Report, Setup, Strict
from copilot.vector.models import PastIncidentRow, RunbookChunk
from copilot.vector.search import search_words

Source = Literal["simulated", "recorded", "live"]


class Credentials(Strict):
    username: str = Field(max_length=50)
    password: str = Field(max_length=200)


class SignInPage(Strict):
    demo: Credentials | None = Field(description="The public read-only account, if there is one")


class SessionCreated(Strict):
    token: str
    username: str
    role: Role


class AlertView(Strict):
    id: str = Field(examples=["AL-1001"])
    alert: Alert
    source: Source
    created_by: str | None
    status: Status | None = Field(description="Of the newest investigation")
    summary: str | None


class IncidentRequest(Strict):
    alert_id: str
    setup: Setup = Setup.MULTI


class IncidentCreated(Strict):
    id: str
    status: Status


class ReviewView(Strict):
    decision: Decision
    reason: str
    reviewed_by: str | None
    at: datetime


class IncidentView(Strict):
    id: str
    status: Status
    alert: Alert
    report: Report | None
    error: str | None
    started_by: str | None
    started_at: datetime | None
    review: ReviewView | None


class RunView(Strict):
    """One investigation in the list of all of them. The report has the details."""

    id: str
    alert_id: str | None
    title: str
    service: str
    status: Status
    started_by: str | None
    started_at: datetime
    outcome: Outcome | None
    summary: str | None
    cause_service: str | None
    fault_type: FaultType | None
    confidence: float | None
    cost: float | None
    duration_s: float | None
    review: ReviewView | None


class ServiceNode(Strict):
    name: str
    kind: Literal["service", "database"]
    team: str | None
    depends_on: list[str]


Knowledge = Literal["runbooks", "incidents"]


class Document(Strict):
    source: str
    service: str
    content: str


class AuditView(Strict):
    at: datetime
    actor: str
    action: Action
    subject: str | None
    detail: str | None


class AlertDetail(AlertView):
    investigations: list[IncidentView] = Field(description="Newest first")


class ReviewRequest(Strict):
    decision: Decision
    reason: str = Field(min_length=1, max_length=2000)
    hypothesis: int = Field(default=0, ge=0, description="Zero-based index in the report")


def _source(scenario_id: str | None) -> Source:
    if scenario_id is None:
        return "live"
    return "simulated" if scenario_id.startswith("syn-") else "recorded"


def _alert_view(saved: SavedAlert) -> AlertView:
    return AlertView(
        id=f"AL-{saved.id}",
        alert=saved.alert,
        source=_source(saved.scenario_id),
        created_by=saved.created_by,
        status=saved.status,
        summary=saved.summary,
    )


def _view(item: Investigation) -> IncidentView:
    return IncidentView(
        id=item.id,
        status=item.status,
        alert=item.alert,
        report=item.report,
        error=item.error,
        started_by=item.started_by,
        started_at=item.started_at,
        review=_review_view(item.review),
    )


def _review_view(review: Review | None) -> ReviewView | None:
    return ReviewView(**asdict(review)) if review else None


def _run_view(run: Run) -> RunView:
    return RunView(
        id=run.id,
        alert_id=f"AL-{run.alert_id}" if run.alert_id else None,
        title=run.alert.title,
        service=run.alert.service,
        status=run.status,
        started_by=run.started_by,
        started_at=run.started_at,
        outcome=run.outcome,
        summary=run.summary,
        cause_service=run.cause.service if run.cause else None,
        fault_type=run.cause.fault_type if run.cause else None,
        confidence=run.cause.confidence if run.cause else None,
        cost=run.stats.cost if run.stats else None,
        duration_s=run.stats.duration_s if run.stats else None,
        review=_review_view(run.review),
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _runner(request: Request) -> IncidentRunner:
    runner: IncidentRunner = request.app.state.runner
    return runner


def _store(request: Request) -> Store:
    store: Store = request.app.state.store
    return store


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def _accounts(request: Request) -> Accounts:
    accounts: Accounts = request.app.state.accounts
    return accounts


RunnerDep = Annotated[IncidentRunner, Depends(_runner)]
StoreDep = Annotated[Store, Depends(_store)]
ServicesDep = Annotated[Services, Depends(_services)]
AccountsDep = Annotated[Accounts, Depends(_accounts)]


def _token(authorization: Annotated[str, Header()] = "") -> str:
    scheme, _, token = authorization.partition(" ")
    return token if scheme.lower() == "bearer" else ""


TokenDep = Annotated[str, Depends(_token)]


async def _reader(token: TokenDep, accounts: AccountsDep) -> User:
    user = await asyncio.to_thread(accounts.user, token) if token else None
    if user is None:
        raise HTTPException(401, "Sign in first")
    return user


Reader = Annotated[User, Depends(_reader)]


async def _writer(user: Reader) -> User:
    if user.role != "user":
        raise HTTPException(403, "The demo account can only read")
    return user


Writer = Annotated[User, Depends(_writer)]


async def _find_alert(store: Store, alert_id: str) -> SavedAlert:
    match = re.fullmatch(r"AL-([0-9]{1,15})", alert_id)
    saved = await asyncio.to_thread(store.alert, int(match[1])) if match else None
    if saved is None:
        raise HTTPException(404, "No such alert")
    return saved


def create_app(
    services: Services | None = None,
    store: Store | None = None,
    accounts: Accounts | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is None:
            load_dotenv()
        active = services or Services(Settings.from_env())
        setup_logging(active.settings.log_level)
        app.state.services = active
        app.state.store = store or PostgresStore(active.writer)
        app.state.accounts = accounts or Accounts(active.writer)
        app.state.runner = IncidentRunner(active, app.state.store)
        try:
            await asyncio.to_thread(app.state.store.fail_interrupted)
            await asyncio.to_thread(app.state.accounts.set_demo, active.settings.demo_password)
        except Exception as exc:
            log.warning("startup_database_error", extra={"fields": {"error": type(exc).__name__}})
        yield
        await app.state.runner.close()
        active.close()

    limit = SignInLimit()
    app = FastAPI(title="Incident Root-Cause Copilot", lifespan=lifespan)

    @app.get("/health")
    async def health(services: ServicesDep) -> dict[str, str]:
        def postgres() -> None:
            with services.reader.connect() as connection:
                connection.execute(text("SELECT 1"))

        async def check(probe: Callable[[], Any]) -> str:
            try:
                await asyncio.to_thread(probe)
            except Exception as exc:
                return f"unavailable ({type(exc).__name__})"
            return "ok"

        graph = check(lambda: services.graph.read(queries.PING))
        states = await asyncio.gather(check(postgres), graph)
        return {"postgres": states[0], "neo4j": states[1]}

    # --- Sign-in ----------------------------------------------------------------

    @app.get("/login")
    async def sign_in_page(services: ServicesDep) -> SignInPage:
        password = services.settings.demo_password
        return SignInPage(
            demo=Credentials(username=DEMO_USER, password=password) if password else None
        )

    @app.post("/login")
    async def sign_in(
        body: Credentials, accounts: AccountsDep, x_forwarded_for: Annotated[str, Header()] = ""
    ) -> SessionCreated:
        username = body.username.strip().lower()
        if limit.blocked(x_forwarded_for, username):
            raise HTTPException(429, "Too many failed tries. Wait 15 minutes.")
        found = await asyncio.to_thread(accounts.sign_in, username, body.password)
        if found is None:
            limit.failed(x_forwarded_for, username)
            raise HTTPException(401, "Wrong username or password")
        token, user = found
        return SessionCreated(token=token, username=user.username, role=user.role)

    @app.post("/logout", status_code=204)
    async def sign_out(user: Reader, token: TokenDep, accounts: AccountsDep) -> None:
        await asyncio.to_thread(accounts.sign_out, token)

    # --- Alerts -----------------------------------------------------------------

    @app.get("/services")
    async def service_names(user: Reader, services: ServicesDep) -> list[str]:
        return sorted(services.topology.names)

    @app.get("/alerts")
    async def alerts(user: Reader, store: StoreDep) -> list[AlertView]:
        return [_alert_view(saved) for saved in await asyncio.to_thread(store.alerts)]

    @app.post("/alerts", status_code=201)
    async def add_alert(
        body: Alert, user: Writer, store: StoreDep, services: ServicesDep
    ) -> AlertView:
        if body.service not in services.topology.names:
            raise HTTPException(422, "There is no such service")
        number = await asyncio.to_thread(store.add_alert, body, user.username)
        return _alert_view(SavedAlert(number, body, created_by=user.username))

    @app.get("/alerts/{alert_id}")
    async def alert_detail(alert_id: str, user: Reader, store: StoreDep) -> AlertDetail:
        saved = await _find_alert(store, alert_id)
        found = await asyncio.to_thread(store.investigations, saved.id)
        return AlertDetail(
            **_alert_view(saved).model_dump(), investigations=[_view(item) for item in found]
        )

    # --- Investigations -----------------------------------------------------------

    @app.post("/incidents", status_code=202)
    async def create(
        body: IncidentRequest, user: Writer, runner: RunnerDep, store: StoreDep
    ) -> IncidentCreated:
        saved = await _find_alert(store, body.alert_id)
        try:
            incident_id = await runner.start(saved, body.setup, user.username)
        except AlreadyRunning as exc:
            raise HTTPException(409, "This alert is already being investigated") from exc
        return IncidentCreated(id=incident_id, status="running")

    @app.get("/incidents")
    async def runs(user: Reader, store: StoreDep) -> list[RunView]:
        return [_run_view(run) for run in await asyncio.to_thread(store.runs)]

    @app.get("/incidents/{incident_id}")
    async def get(incident_id: str, user: Reader, store: StoreDep) -> IncidentView:
        item = await asyncio.to_thread(store.get, incident_id)
        if item is None:
            raise HTTPException(404, "No such incident")
        return _view(item)

    @app.get("/incidents/{incident_id}/stream")
    async def stream(
        incident_id: str, user: Reader, store: StoreDep, runner: RunnerDep
    ) -> StreamingResponse:
        live = runner.stream(incident_id)
        saved = None
        if live is None:
            saved = await asyncio.to_thread(store.get, incident_id)
            if saved is None:
                raise HTTPException(404, "No such incident")

        async def events() -> AsyncIterator[str]:
            if live is not None:
                async for item in live.follow():
                    yield _sse(item["event"], item["data"])
            elif saved is not None and saved.report:
                yield _sse("report", saved.report.model_dump(mode="json"))
            else:
                message = (saved.error if saved else None) or "The run did not finish"
                yield _sse("failed", {"message": message})

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/incidents/{incident_id}/review")
    async def review(
        incident_id: str,
        body: ReviewRequest,
        user: Writer,
        store: StoreDep,
        runner: RunnerDep,
    ) -> IncidentView:
        item = await asyncio.to_thread(store.get, incident_id)
        if item is None:
            raise HTTPException(404, "No such incident")
        if item.report is None:
            raise HTTPException(409, "This investigation has no report to review")
        found = item.report.hypotheses
        hypothesis = found[body.hypothesis] if body.hypothesis < len(found) else None
        if body.decision == "accept" and hypothesis is None:
            raise HTTPException(422, "There is no such hypothesis to accept")
        try:
            await asyncio.to_thread(
                store.review,
                incident_id,
                body.decision,
                body.reason,
                hypothesis,
                user.username,
            )
        except AlreadyReviewed as exc:
            raise HTTPException(409, "This incident was already reviewed") from exc
        if body.decision == "accept" and hypothesis is not None:
            await runner.save_accepted(incident_id, item.alert, hypothesis)
        updated = await asyncio.to_thread(store.get, incident_id)
        assert updated is not None
        return _view(updated)

    # --- Background information -----------------------------------------------------

    @app.get("/topology")
    async def topology(user: Reader, services: ServicesDep) -> list[ServiceNode]:
        def read() -> list[dict[str, Any]]:
            return services.graph.read(queries.SERVICE_MAP, system=services.topology.system)

        try:
            rows = await asyncio.to_thread(read)
        except Exception as exc:
            log.warning("topology_failed", extra={"fields": {"error": type(exc).__name__}})
            raise HTTPException(503, "The service map is not available now") from exc
        return [ServiceNode.model_validate(row) for row in rows]

    @app.get("/knowledge")
    async def knowledge(
        user: Reader,
        services: ServicesDep,
        kind: Knowledge = "runbooks",
        query: Annotated[str, Query(max_length=200)] = "",
    ) -> list[Document]:
        """Keyword search, so visitors can't spend anything on embeddings."""
        table = RunbookChunk if kind == "runbooks" else PastIncidentRow
        rows = await asyncio.to_thread(search_words, services.reader, table, query, 30)
        return [
            Document(source=row["source_id"], service=row["service"], content=row["content"])
            for row in rows
        ]

    @app.get("/audit")
    async def audit_trail(user: Reader, store: StoreDep) -> list[AuditView]:
        """The public demo account doesn't see who signed in."""
        events = await asyncio.to_thread(store.audit, include_accounts=user.role == "user")
        return [AuditView(**asdict(event)) for event in events]

    return app


app = create_app()
