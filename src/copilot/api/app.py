"""FastAPI app (SPEC.md section 7). Has no login, so keep it on a private address.

`DEMO_DAILY_LIMIT` makes it safe to put the web page in front of it on the internet.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import Field, model_validator
from sqlalchemy import text

from copilot.api.runner import IncidentRunner
from copilot.api.store import (
    AlreadyReviewed,
    Decision,
    Investigation,
    PostgresStore,
    Status,
    Store,
)
from copilot.config import Settings, load_dotenv
from copilot.graph import queries
from copilot.obs import log, setup_logging
from copilot.scenarios.loader import SPLITS, ScenarioNotFound, list_scenarios
from copilot.services import Services
from copilot.state import Alert, Report, Setup, Strict


class IncidentRequest(Strict):
    """Send either a live alert or the id of a recorded scenario."""

    alert: Alert | None = None
    scenario: str | None = None
    setup: Setup = Setup.MULTI

    @model_validator(mode="after")
    def _one_source(self) -> IncidentRequest:
        if (self.alert is None) == (self.scenario is None):
            raise ValueError("send exactly one of 'alert' and 'scenario'")
        return self


class IncidentCreated(Strict):
    id: str
    status: Status


class IncidentView(Strict):
    id: str
    status: Status
    alert: Alert
    report: Report | None
    error: str | None


class DemoStatus(Strict):
    enabled: bool
    left: int = Field(description="Investigations that can still start in this 24-hour window")


class ReviewRequest(Strict):
    decision: Decision
    reason: str = Field(min_length=1, max_length=2000)
    hypothesis: int = Field(default=0, ge=0, description="Zero-based index in the report")


def _view(item: Investigation) -> IncidentView:
    return IncidentView(
        id=item.id, status=item.status, alert=item.alert, report=item.report, error=item.error
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _demo_left(settings: Settings, store: Store) -> int:
    since = datetime.now(UTC) - timedelta(hours=24)
    started = await asyncio.to_thread(store.started_since, since)
    return max(0, settings.demo_daily_limit - started)


def _runner(request: Request) -> IncidentRunner:
    runner: IncidentRunner = request.app.state.runner
    return runner


def _store(request: Request) -> Store:
    store: Store = request.app.state.store
    return store


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


RunnerDep = Annotated[IncidentRunner, Depends(_runner)]
StoreDep = Annotated[Store, Depends(_store)]
ServicesDep = Annotated[Services, Depends(_services)]


def create_app(services: Services | None = None, store: Store | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is None:
            load_dotenv()
        active = services or Services(Settings.from_env())
        setup_logging(active.settings.log_level)
        app.state.services = active
        app.state.store = store or PostgresStore(active.writer)
        app.state.runner = IncidentRunner(active, app.state.store)
        try:
            await asyncio.to_thread(app.state.store.fail_interrupted)
        except Exception as exc:
            log.warning("startup_database_error", extra={"fields": {"error": type(exc).__name__}})
        yield
        await app.state.runner.close()
        active.close()

    # One at a time, so that simultaneous visitors can't pass the daily limit together.
    demo_lock = asyncio.Lock()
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

    @app.get("/scenarios")
    async def scenarios(services: ServicesDep) -> list[str]:
        root = services.settings.scenarios_dir
        return [name for split in SPLITS for name in list_scenarios(root, split)]

    @app.get("/demo")
    async def demo(services: ServicesDep, store: StoreDep) -> DemoStatus:
        if not services.settings.demo_daily_limit:
            return DemoStatus(enabled=False, left=0)
        return DemoStatus(enabled=True, left=await _demo_left(services.settings, store))

    @app.post("/incidents", status_code=202)
    async def create(
        body: IncidentRequest, runner: RunnerDep, services: ServicesDep, store: StoreDep
    ) -> IncidentCreated:
        public = services.settings.demo_daily_limit > 0
        alert = body.alert
        if public and alert is not None:
            raise HTTPException(403, "The public demo only runs saved scenarios")
        if body.scenario is not None:
            try:
                alert = await asyncio.to_thread(services.scenario_alert, body.scenario)
            except ScenarioNotFound as exc:
                raise HTTPException(404, str(exc)) from exc
        assert alert is not None
        if not public:
            incident_id = await runner.start(alert, body.scenario, body.setup)
        else:
            async with demo_lock:
                if not await _demo_left(services.settings, store):
                    raise HTTPException(429, "Today's demo limit is reached. Open a recent one.")
                incident_id = await runner.start(alert, body.scenario, body.setup)
        return IncidentCreated(id=incident_id, status="running")

    @app.get("/incidents")
    async def recent(
        store: StoreDep, limit: Annotated[int, Query(ge=1, le=100)] = 20
    ) -> list[IncidentView]:
        return [_view(item) for item in await asyncio.to_thread(store.recent, limit)]

    @app.get("/incidents/{incident_id}")
    async def get(incident_id: str, store: StoreDep) -> IncidentView:
        item = await asyncio.to_thread(store.get, incident_id)
        if item is None:
            raise HTTPException(404, "No such incident")
        return _view(item)

    @app.get("/incidents/{incident_id}/stream")
    async def stream(incident_id: str, store: StoreDep, runner: RunnerDep) -> StreamingResponse:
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
        store: StoreDep,
        runner: RunnerDep,
        services: ServicesDep,
    ) -> IncidentView:
        if services.settings.demo_daily_limit:
            raise HTTPException(403, "Reviews are off in the public demo")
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
                store.review, incident_id, body.decision, body.reason, hypothesis
            )
        except AlreadyReviewed as exc:
            raise HTTPException(409, "This incident was already reviewed") from exc
        if body.decision == "accept" and hypothesis is not None:
            await runner.save_accepted(incident_id, item.alert, hypothesis)
        updated = await asyncio.to_thread(store.get, incident_id)
        assert updated is not None
        return _view(updated)

    return app


app = create_app()
