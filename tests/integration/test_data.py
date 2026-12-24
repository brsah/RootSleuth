"""Schema, ingestion, hybrid search, isolation and read-only access."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from neo4j.exceptions import Neo4jError
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError

from copilot.scenarios.format import LogLine
from copilot.scenarios.loader import load_runbooks
from copilot.services import Services
from copilot.tools.base import ToolContext
from copilot.tools.evidence import get_evidence
from copilot.tools.knowledge import find_similar_incidents, search_runbooks
from copilot.tools.logs import search_logs
from copilot.tools.metrics import get_metric
from copilot.tools.topology import (
    get_blast_radius,
    get_dependencies,
    get_recent_changes,
    get_trace_problems,
)
from copilot.vector.ingest import load_logs
from copilot.vector.models import Base, LogTemplate, PastIncidentRow, RawLog


@pytest.fixture
def ctx(services: Services) -> ToolContext:
    return services.scenario_context("syn-019")


def count(services: Services, table: Any) -> int:
    with services.reader.connect() as connection:
        return connection.scalar(select(func.count()).select_from(table)) or 0


def test_migrations_match_the_models(services: Services) -> None:
    with services.writer.connect() as connection:
        context = MigrationContext.configure(connection)
        assert compare_metadata(context, Base.metadata) == []


def test_loading_twice_adds_nothing(services: Services) -> None:
    before = [count(services, t) for t in (LogTemplate, RawLog, PastIncidentRow)]
    nodes = services.graph.read("MATCH (n) RETURN count(n) AS n")
    edges = services.graph.read("MATCH ()-[r]->() RETURN count(r) AS n")
    services.seed()
    services.ingest_scenario("syn-019")
    assert [count(services, t) for t in (LogTemplate, RawLog, PastIncidentRow)] == before
    assert services.graph.read("MATCH (n) RETURN count(n) AS n") == nodes
    assert services.graph.read("MATCH ()-[r]->() RETURN count(r) AS n") == edges


def test_log_search_filters_by_service_and_text(ctx: ToolContext) -> None:
    everything = search_logs(ctx, "all", "").items
    assert everything
    payment = search_logs(ctx, "payment", "error failed").items
    assert payment
    assert all(item.evidence.summary.startswith("payment") for item in payment)


def test_exact_words_are_found_by_full_text_search(services: Services, ctx: ToolContext) -> None:
    at = ctx.window.alert_at
    lines = [
        LogLine(ts=at, service="payment", level="INFO", body=f"routine message {word}")
        for word in ("alpha", "beta", "gamma", "delta")
    ]
    lines.append(LogLine(ts=at, service="payment", level="ERROR", body="ECONNREFUSED on dial"))
    load_logs(services.writer, services.embedder, "fts-test", lines, ctx.window)
    from dataclasses import replace

    found = search_logs(replace(ctx, scenario_id="fts-test"), "payment", "why ECONNREFUSED").items
    assert "ECONNREFUSED" in found[0].evidence.summary


def test_scenarios_never_mix(services: Services) -> None:
    """SPEC.md section 8: queries for one scenario never return data of the other."""
    one, two = (services.scenario_context(name) for name in ("syn-004", "syn-019"))
    for tool in (search_logs,):
        ids = [{i.evidence.id for i in tool(c, "all", "", 60).items} for c in (one, two)]
        assert ids[0]
        assert not ids[0] & ids[1]
    changes = [{i.evidence.id for i in get_recent_changes(c, "all", 60).items} for c in (one, two)]
    assert changes[0]
    assert all(name.startswith("change/syn-004:") for name in changes[0])
    assert all(name.startswith("change/syn-019:") for name in changes[1])
    foreign = [*ids[0], *changes[0]]
    for evidence_id in foreign:
        output = get_evidence(two, evidence_id)
        assert output.items == []
        assert "No evidence found" in output.note


def test_every_evidence_id_can_be_looked_up(ctx: ToolContext) -> None:
    items = [
        *get_metric(ctx, "all", "all").items[:3],
        *search_logs(ctx, "all", "").items[:3],
        *get_trace_problems(ctx, "all").items[:3],
        *get_recent_changes(ctx, "all", 60).items[:3],
        *get_dependencies(ctx, "checkout").items,
        *get_blast_radius(ctx, "payment").items,
        *search_runbooks(ctx, "connection pool exhausted").items[:2],
        *find_similar_incidents(ctx, "memory grows until restart").items[:2],
    ]
    assert {item.evidence.source for item in items} == {"metrics", "logs", "topology", "knowledge"}
    for item in items:
        again = get_evidence(ctx, item.evidence.id).items[0].evidence
        assert again.id == item.evidence.id


def test_the_graph_follows_dependencies(ctx: ToolContext) -> None:
    affected = get_blast_radius(ctx, "payment").items[0].evidence.summary
    assert "checkout" in affected
    assert "frontend" in affected
    assert "payment" in get_dependencies(ctx, "checkout").items[0].evidence.summary


def test_every_runbook_can_be_found_by_its_title(services: Services, ctx: ToolContext) -> None:
    for runbook in load_runbooks(services.settings.seed_dir):
        texts = [i.evidence.summary for i in search_runbooks(ctx, runbook.title).items[:3]]
        assert any(runbook.title in t for t in texts), runbook.title


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM runbooks",
        "INSERT INTO raw_logs (scenario_id) VALUES ('x')",
        "CREATE TABLE x (id int)",
        "SELECT * FROM reviews",
        "SELECT * FROM users",
        "SELECT * FROM sessions",
        "SELECT * FROM alerts",
        "SELECT * FROM audit_events",
    ],
)
def test_the_tool_account_cannot_change_postgres(services: Services, statement: str) -> None:
    with pytest.raises(DBAPIError), services.reader.connect() as connection:
        connection.execute(text(statement))
    # The account has no write permission even without the read-only setting.
    with pytest.raises(DBAPIError), services.reader.connect() as connection:
        connection.execute(text("SET default_transaction_read_only = off"))
        connection.commit()
        connection.execute(text(statement))


def test_tool_queries_cannot_change_the_graph(services: Services) -> None:
    with pytest.raises(Neo4jError):
        services.graph.read("CREATE (n:Service {name: 'evil'})")
    assert services.graph.read("MATCH (n {name: 'evil'}) RETURN n") == []


def test_quotes_in_queries_are_only_text(services: Services, ctx: ToolContext) -> None:
    before = count(services, RawLog)
    search_logs(ctx, "payment", "'); DROP TABLE raw_logs; --")
    search_runbooks(ctx, "') RETURN 1 //")
    assert count(services, RawLog) == before


def test_accepted_incidents_are_searchable_until_the_reset(
    services: Services, ctx: ToolContext
) -> None:
    from copilot.scenarios.format import PastIncident

    title = "Zebra outage on quote"
    incident = PastIncident(
        id="inc-zebra",
        title=title,
        service="quote",
        fault_type="memory_leak",
        affected=["shipping"],
        summary="Zebra cache grew without limit",
        at=datetime.now(UTC),
    )
    services.add_past_incident(incident)
    found = find_similar_incidents(ctx, "zebra cache").items
    assert "ebra" in found[0].evidence.summary
    services.reset_past_incidents()
    found = find_similar_incidents(ctx, "zebra cache").items
    assert not any("ebra" in item.evidence.summary for item in found)


async def test_an_mcp_server_runs_as_its_own_program(services: Services) -> None:
    """Other MCP clients can start any server over stdio."""
    s = services.settings
    env = {
        **os.environ,
        "DATABASE_URL": s.database_url,
        "DATABASE_RO_URL": s.database_ro_url,
        "NEO4J_URI": s.neo4j_uri,
        "NEO4J_PASSWORD": s.neo4j_password.get_secret_value(),
        "SCENARIOS_DIR": str(s.scenarios_dir),
        "EMBEDDING_PROVIDER": "hash",
        "LLM_PROVIDER": "offline",
    }
    arguments = ["-m", "copilot.tools.server", "topology", "--scenario", "syn-019"]
    program = StdioServerParameters(command=sys.executable, args=arguments, env=env)
    async with stdio_client(program) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        assert len((await session.list_tools()).tools) == 4
        result = await session.call_tool("get_blast_radius", {"service": "payment"})
    assert "checkout" in str(result.content)
