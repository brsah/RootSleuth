"""Runs investigations in the background and streams their progress."""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from copilot.api.store import SavedAlert, Store
from copilot.obs import log
from copilot.scenarios.format import PastIncident
from copilot.services import Services
from copilot.state import Alert, Gap, Hypothesis, Report, Setup

KEPT_STREAMS = 100
Event = dict[str, Any]


@dataclass
class Stream:
    """Keeps every event, so a client that connects late still sees the start."""

    events: list[Event] = field(default_factory=list)
    closed: bool = False
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)

    async def publish(self, event: str, data: dict[str, Any], *, last: bool = False) -> None:
        async with self.changed:
            self.events.append({"event": event, "data": data})
            self.closed = self.closed or last
            self.changed.notify_all()

    async def follow(self) -> AsyncIterator[Event]:
        position = 0
        while True:
            async with self.changed:
                await self.changed.wait_for(
                    lambda seen=position: len(self.events) > seen or self.closed  # type: ignore[misc]
                )
                batch, done = self.events[position:], self.closed
            for event in batch:
                yield event
            position += len(batch)
            if done and position >= len(self.events):
                return


class IncidentRunner:
    def __init__(self, services: Services, store: Store) -> None:
        self._services = services
        self._store = store
        self._limit = asyncio.Semaphore(services.settings.max_concurrent_incidents)
        self._streams: OrderedDict[str, Stream] = OrderedDict()
        self._tasks: set[asyncio.Task[None]] = set()

    def stream(self, incident_id: str) -> Stream | None:
        return self._streams.get(incident_id)

    async def start(self, saved: SavedAlert, setup: Setup, started_by: str) -> str:
        incident_id = f"inc-{uuid.uuid4().hex[:12]}"
        await asyncio.to_thread(self._store.create, incident_id, saved, started_by)
        stream = self._streams[incident_id] = Stream()
        while len(self._streams) > KEPT_STREAMS:
            self._streams.popitem(last=False)
        task = asyncio.create_task(
            self._run(incident_id, saved.alert, saved.scenario_id, setup, stream)
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return incident_id

    async def _run(
        self, incident_id: str, alert: Alert, scenario: str | None, setup: Setup, stream: Stream
    ) -> None:
        pending: set[asyncio.Task[None]] = set()
        order = asyncio.Lock()

        def emit(event: str, data: dict[str, Any]) -> None:
            async def send() -> None:
                async with order:
                    await stream.publish(event, data)

            task = asyncio.create_task(send())
            pending.add(task)
            task.add_done_callback(pending.discard)

        report: Report | None = None
        error: str | None = None
        try:
            async with self._limit:
                report = await self._investigate(incident_id, alert, scenario, setup, emit)
        except Exception as exc:
            log.exception("investigation_failed", extra={"fields": {"incident_id": incident_id}})
            error = f"The investigation failed ({type(exc).__name__})"
        try:
            await asyncio.to_thread(self._store.finish, incident_id, report, error)
        except Exception as exc:
            log.exception("report_not_saved", extra={"fields": {"incident_id": incident_id}})
            error = f"The report could not be saved ({type(exc).__name__})"
        await asyncio.gather(*pending, return_exceptions=True)
        if error:
            await stream.publish("failed", {"message": error}, last=True)
        elif report:
            await stream.publish("report", report.model_dump(mode="json"), last=True)

    async def _investigate(
        self, incident_id: str, alert: Alert, scenario: str | None, setup: Setup, emit: Any
    ) -> Report:
        services = self._services
        problems: list[str] = []
        if scenario:
            context = await asyncio.to_thread(services.scenario_context, scenario)
        else:
            emit("collecting", {"message": "Copying logs and changes for this incident"})
            problems = await asyncio.to_thread(services.ingest_live, incident_id, alert)
            context = await asyncio.to_thread(services.live_context, incident_id, alert)
        report = await services.run(incident_id, alert, context, setup, emit)
        if problems:
            gaps = [Gap(source="ingestion", message=problem) for problem in problems]
            report = report.model_copy(update={"gaps": [*report.gaps, *gaps], "partial": True})
        return report

    async def save_accepted(self, incident_id: str, alert: Alert, hypothesis: Hypothesis) -> None:
        """Make an accepted result searchable as a past incident."""
        incident = PastIncident(
            id=incident_id,
            title=alert.title,
            at=alert.starts_at,
            service=hypothesis.service,
            fault_type=hypothesis.fault_type.value,
            affected=[alert.service],
            summary=hypothesis.cause,
        )
        await asyncio.to_thread(self._services.add_past_incident, incident)

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
