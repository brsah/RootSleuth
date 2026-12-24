"""Knowledge server: runbooks and past incidents."""

from __future__ import annotations

from typing import Any

from copilot.state import Evidence
from copilot.tools.base import ToolContext, ToolInputError, ToolItem, ToolOutput, shorten
from copilot.vector import search
from copilot.vector.models import PastIncidentRow, RunbookChunk

LIMIT = 5


def runbook_item(row: dict[str, Any]) -> ToolItem:
    return ToolItem(
        evidence=Evidence(
            id=f"runbook/{row['id']}",
            source="knowledge",
            summary=f"Runbook {row['source_id']}: {shorten(row['content'], 300)}",
            reference={"table": "runbooks", "id": row["id"], "source_id": row["source_id"]},
        ),
        data={"text": shorten(row["content"], 1200)},
    )


def incident_item(row: dict[str, Any]) -> ToolItem:
    return ToolItem(
        evidence=Evidence(
            id=f"incident/{row['id']}",
            source="knowledge",
            summary=f"Past incident {row['source_id']}: {shorten(row['content'], 360)}",
            reference={"table": "past_incidents", "id": row["id"], "source_id": row["source_id"]},
        )
    )


def search_runbooks(ctx: ToolContext, query: str) -> ToolOutput:
    """Search runbooks by meaning and exact words. They describe symptoms and safe checks."""
    rows = search.search_knowledge(
        ctx.engine, ctx.embedder, RunbookChunk, _required(query), limit=LIMIT
    )
    return ToolOutput(
        items=[runbook_item(row) for row in rows], note="" if rows else "No runbooks found."
    )


def find_similar_incidents(ctx: ToolContext, query: str) -> ToolOutput:
    """Search past incidents by symptoms. A similar one is a lead, not proof of the same cause."""
    rows = search.search_knowledge(
        ctx.engine, ctx.embedder, PastIncidentRow, _required(query), limit=LIMIT
    )
    return ToolOutput(
        items=[incident_item(row) for row in rows], note="" if rows else "No past incidents found."
    )


def _required(query: str) -> str:
    if not query.strip():
        raise ToolInputError("The query is empty. Describe the symptoms.")
    return query
