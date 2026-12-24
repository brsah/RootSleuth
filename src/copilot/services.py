"""Connects settings, databases, tools and agents."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import get_args

from sqlalchemy import Engine

from copilot.agents.base import Emit, Runtime
from copilot.agents.workflow import investigate
from copilot.budget import Budget
from copilot.config import Settings
from copilot.graph import ingest as graph_ingest
from copilot.graph.client import GraphClient
from copilot.llm import LLM, create_llm
from copilot.obs import Tracer
from copilot.scenarios.format import PastIncident, Topology
from copilot.scenarios.live import fetch_logs
from copilot.scenarios.loader import (
    find_scenario,
    load_alert,
    load_changes,
    load_past_incidents,
    load_runbooks,
    load_scenario,
    load_topology,
)
from copilot.state import Alert, Report, Setup, TimeWindow
from copilot.tools.backends import OfflineMetrics, OfflineTraces, live_backends
from copilot.tools.base import ServerName, ToolContext
from copilot.tools.server import build_server
from copilot.vector import ingest as vector_ingest
from copilot.vector.db import reader_engine, writer_engine
from copilot.vector.embeddings import Embedder, create_embedder


class Services:
    """One instance per process. Connections open on first use."""

    def __init__(self, settings: Settings, llm: LLM | None = None) -> None:
        self.settings = settings
        self.tracer = Tracer.from_env()
        self._llm = llm

    @cached_property
    def llm(self) -> LLM:
        return self._llm or create_llm(self.settings)

    @cached_property
    def topology(self) -> Topology:
        return load_topology(self.settings.seed_dir)

    @cached_property
    def writer(self) -> Engine:
        return writer_engine(self.settings)

    @cached_property
    def reader(self) -> Engine:
        return reader_engine(self.settings)

    @cached_property
    def graph(self) -> GraphClient:
        return GraphClient.from_settings(self.settings)

    @cached_property
    def embedder(self) -> Embedder:
        return create_embedder(self.settings)

    def window(self, alert: Alert) -> TimeWindow:
        return TimeWindow.around(
            alert.starts_at, self.settings.lookback_min, self.settings.tail_min
        )

    # --- Ingestion ----------------------------------------------------------

    def seed(self) -> None:
        """Load everything that all scenarios share."""
        graph_ingest.create_constraints(self.graph)
        graph_ingest.load_topology(self.graph, self.topology)
        runbooks = load_runbooks(self.settings.seed_dir)
        graph_ingest.load_runbooks(self.graph, self.topology.system, runbooks)
        vector_ingest.load_runbooks(self.writer, self.embedder, runbooks)
        self.reset_past_incidents()

    def reset_past_incidents(self) -> None:
        """Go back to the hand-written set, as SPEC.md section 8 requires before each run."""
        self._save_incidents(load_past_incidents(self.settings.seed_dir), replace=True)

    def add_past_incident(self, incident: PastIncident) -> None:
        self._save_incidents([incident], replace=False)

    def _save_incidents(self, incidents: Sequence[PastIncident], *, replace: bool) -> None:
        vector_ingest.load_past_incidents(self.writer, self.embedder, incidents, replace=replace)
        graph_ingest.load_incidents(self.graph, self.topology.system, incidents, replace=replace)

    def ingest_scenario(self, scenario_id: str) -> None:
        scenario = load_scenario(find_scenario(self.settings.scenarios_dir, scenario_id))
        graph_ingest.load_changes(self.graph, self.topology.system, scenario.id, scenario.changes)
        window = self.window(scenario.alert)
        vector_ingest.load_logs(self.writer, self.embedder, scenario.id, scenario.logs, window)

    def ingest_live(self, incident_id: str, alert: Alert) -> list[str]:
        """Copy a live incident's logs and changes. Returns what could not be loaded."""
        problems = []
        window = self.window(alert)
        try:
            logs = fetch_logs(self.settings, self.topology.names, window)
            vector_ingest.load_logs(self.writer, self.embedder, incident_id, logs, window)
        except Exception as exc:
            problems.append(f"logs could not be loaded ({type(exc).__name__})")
        try:
            changes = [c for c in load_changes(self.settings.changes_file) if c.at <= window.end]
            graph_ingest.load_changes(self.graph, self.topology.system, incident_id, changes)
        except Exception as exc:
            problems.append(f"changes could not be loaded ({type(exc).__name__})")
        return problems

    # --- Investigation ------------------------------------------------------

    def scenario_alert(self, scenario_id: str) -> Alert:
        return load_alert(find_scenario(self.settings.scenarios_dir, scenario_id))

    def scenario_context(self, scenario_id: str) -> ToolContext:
        folder = find_scenario(self.settings.scenarios_dir, scenario_id)
        return ToolContext(
            scenario_id=scenario_id,
            system=self.topology.system,
            window=self.window(load_alert(folder)),
            services=tuple(self.topology.names),
            metrics=OfflineMetrics(folder),
            traces=OfflineTraces(folder),
            engine=self.reader,
            graph=self.graph,
            embedder=self.embedder,
        )

    def live_context(self, incident_id: str, alert: Alert) -> ToolContext:
        metrics, traces = live_backends(self.settings, self.topology.names)
        return ToolContext(
            scenario_id=incident_id,
            system=self.topology.system,
            window=self.window(alert),
            services=tuple(self.topology.names),
            metrics=metrics,
            traces=traces,
            engine=self.reader,
            graph=self.graph,
            embedder=self.embedder,
        )

    def runtime(self, incident_id: str, context: ToolContext, emit: Emit | None = None) -> Runtime:
        names: tuple[ServerName, ...] = get_args(ServerName)
        return Runtime(
            incident_id=incident_id,
            settings=self.settings,
            llm=self.llm,
            budget=Budget.from_settings(self.settings),
            servers={name: build_server(name, context) for name in names},
            services=context.services,
            tracer=self.tracer,
            emit=emit or (lambda event, data: None),
        )

    async def run(
        self,
        incident_id: str,
        alert: Alert,
        context: ToolContext,
        setup: Setup = Setup.MULTI,
        emit: Emit | None = None,
    ) -> Report:
        runtime = self.runtime(incident_id, context, emit)
        return await investigate(runtime, setup, alert, context.window)

    def close(self) -> None:
        self.tracer.flush()
        for name in ("writer", "reader"):
            if name in self.__dict__:
                self.__dict__[name].dispose()
        if "graph" in self.__dict__:
            self.graph.close()
