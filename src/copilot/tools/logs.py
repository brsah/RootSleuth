"""Logs server: `search_logs`."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from copilot.state import Evidence
from copilot.tools.base import (
    ALL,
    MAX_ITEMS,
    ToolContext,
    ToolItem,
    ToolOutput,
    check_service,
    clamp_window,
    shorten,
)
from copilot.vector import search


def log_item(row: dict[str, Any]) -> ToolItem:
    if row["baseline_count"] == 0:
        change = "new in the incident window"
    else:
        change = f"{row['baseline_count']} times in the baseline"
    return ToolItem(
        evidence=Evidence(
            id=f"log/{row['id']}",
            source="logs",
            summary=(
                f"{row['service']} logged {row['count']} times ({change}), "
                f"first {row['first_seen']:%H:%M} UTC: {shorten(row['content'], 260)}"
            ),
            reference={"table": "log_templates", "id": row["id"], "service": row["service"]},
        ),
        data={"last_seen": f"{row['last_seen']:%H:%M}"},
    )


def search_logs(ctx: ToolContext, service: str, query: str, window: int = 30) -> ToolOutput:
    """Search log patterns by meaning and exact words. Similar lines are grouped and counted.

    service: a service name, or "all".
    query: words to look for, such as "connection refused". Leave empty to list the patterns
      that grew most compared with the baseline.
    window: minutes to look back from the alert, 5 to 30.
    """
    name = None if service == ALL else check_service(ctx, service)
    rows = search.search_logs(
        ctx.engine,
        ctx.embedder,
        scenario_id=ctx.scenario_id,
        service=name,
        query=query,
        start=ctx.window.alert_at - timedelta(minutes=clamp_window(ctx, window)),
        end=ctx.window.end,
        limit=MAX_ITEMS,
    )
    if not rows:
        return ToolOutput(note=f"No log patterns found for {service} in this period.")
    return ToolOutput(items=[log_item(row) for row in rows])
