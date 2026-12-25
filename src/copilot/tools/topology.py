"""Topology server: dependencies, blast radius, recent changes and failing calls."""

from __future__ import annotations

import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

from copilot.graph import queries
from copilot.scenarios.format import SpanRecord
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

SLOW_FACTOR = 3.0
SLOW_MIN_MS = 200.0


def get_dependencies(ctx: ToolContext, service: str) -> ToolOutput:
    """List what a service depends on, directly and indirectly, and which team owns it."""
    check_service(ctx, service)
    rows = ctx.graph.read(queries.DEPENDENCIES, system=ctx.system, service=service)
    if not rows:
        return ToolOutput(note=f"{service} is not in the graph.")
    found = [row for row in rows if row["dependency"]]
    direct = [row["dependency"] for row in found if row["hops"] == 1]
    indirect = [row["dependency"] for row in found if row["hops"] > 1]
    team = rows[0]["team"] or "unknown"
    summary = (
        f"{service} (team {team}) depends directly on {', '.join(direct) or 'nothing'}; "
        f"indirectly on {', '.join(indirect) or 'nothing'}"
    )
    evidence = Evidence(
        id=f"deps/{service}",
        source="topology",
        summary=shorten(summary),
        reference={"query": "DEPENDENCIES", "service": service},
    )
    return ToolOutput(items=[ToolItem(evidence=evidence)])


def get_blast_radius(ctx: ToolContext, service: str) -> ToolOutput:
    """List the services that break, directly or indirectly, when this service fails."""
    check_service(ctx, service)
    rows = ctx.graph.read(queries.BLAST_RADIUS, system=ctx.system, service=service)
    if not rows:
        return ToolOutput(note=f"{service} is not in the graph.")
    affected = [f"{row['affected']} ({row['hops']} hops)" for row in rows if row["affected"]]
    evidence = Evidence(
        id=f"blast/{service}",
        source="topology",
        summary=shorten(f"A fault in {service} can affect: {', '.join(affected) or 'no services'}"),
        reference={"query": "BLAST_RADIUS", "service": service},
    )
    return ToolOutput(items=[ToolItem(evidence=evidence)])


def change_item(ctx: ToolContext, row: dict[str, Any]) -> ToolItem:
    at = datetime.fromisoformat(row["at"].replace("Z", "+00:00"))
    minutes = round((ctx.window.alert_at - at).total_seconds() / 60)
    kind = "Deployment" if row["kind"] == "Deployment" else "Configuration change"
    when = f"{minutes} min before the alert" if minutes >= 0 else f"{-minutes} min after the alert"
    version = f" {row['version']}" if row["version"] else ""
    return ToolItem(
        evidence=Evidence(
            id=f"change/{row['id']}",
            source="topology",
            summary=(
                f"{kind}{version} to {row['service']} at {at:%H:%M} UTC ({when}): "
                f"{shorten(row['description'], 240)}"
            ),
            reference={"query": "CHANGE_BY_ID", "id": row["id"], "service": row["service"]},
        )
    )


def get_recent_changes(ctx: ToolContext, service: str, window: int = 30) -> ToolOutput:
    """List deployments and configuration changes before the alert, latest first.

    service: a service name, or "all".
    window: minutes to look back from the alert, 5 to 30.
    A change close to the start of the problem is a lead, not proof.
    """
    name = None if service == ALL else check_service(ctx, service)
    start = ctx.window.alert_at - timedelta(minutes=clamp_window(ctx, window))
    rows = ctx.graph.read(
        queries.RECENT_CHANGES,
        scenario_id=ctx.scenario_id,
        system=ctx.system,
        service=name,
        start=start.isoformat(),
        end=ctx.window.end.isoformat(),
        limit=MAX_ITEMS,
    )
    if not rows:
        return ToolOutput(note=f"No changes recorded for {service} in this period.")
    return ToolOutput(items=[change_item(ctx, row) for row in rows])


def get_trace_problems(ctx: ToolContext, service: str, window: int = 30) -> ToolOutput:
    """Find failing and unusually slow operations in traces, grouped by operation.

    service: a service name, or "all".
    window: minutes to look back from the alert, 5 to 30.
    `deepest` counts spans with no failing or slow child, so the problem likely starts there.
    """
    name = None if service == ALL else check_service(ctx, service)
    start = ctx.window.alert_at - timedelta(minutes=clamp_window(ctx, window))
    spans = ctx.traces.spans(None, ctx.window.baseline_start, ctx.window.end)
    if not spans:
        return ToolOutput(note="No traces were recorded in this period.")
    normal: dict[tuple[str, str], list[float]] = defaultdict(list)
    for span in spans:
        if span.start < ctx.window.start:
            normal[span.service, span.operation].append(span.duration_ms)

    def is_slow(span: SpanRecord) -> bool:
        before = normal.get((span.service, span.operation))
        usual = statistics.median(before) if before else SLOW_MIN_MS / SLOW_FACTOR
        return span.duration_ms > max(SLOW_FACTOR * usual, SLOW_MIN_MS)

    recent = [span for span in spans if span.start >= start]
    problems = [span for span in recent if span.error or is_slow(span)]
    parents = {(span.trace_id, span.parent_id) for span in problems}
    groups: dict[tuple[str, str, str], list[SpanRecord]] = defaultdict(list)
    for span in problems:
        if name in (None, span.service):
            groups[span.service, span.operation, "failed" if span.error else "slow"].append(span)
    if not groups:
        return ToolOutput(note=f"No failing or slow operations for {service} in this period.")

    items = []
    for (owner, operation, kind), members in groups.items():
        total = sum(1 for s in recent if (s.service, s.operation) == (owner, operation))
        deepest = sum(1 for s in members if (s.trace_id, s.span_id) not in parents)
        typical = statistics.median(s.duration_ms for s in members)
        sample = next((s for s in members if s.message), members[0])
        first = min(s.start for s in members)
        detail = f": {shorten(sample.message, 200)}" if sample.message else ""
        items.append(
            ToolItem(
                evidence=Evidence(
                    id=f"trace/{sample.trace_id}/{sample.span_id}",
                    source="topology",
                    summary=(
                        f"{owner} {operation}: {len(members)} of {total} calls {kind}, "
                        f"median {typical:.0f} ms, {deepest} deepest, "
                        f"first at {first:%H:%M:%S} UTC{detail}"
                    ),
                    reference={"trace_id": sample.trace_id, "service": owner},
                ),
                data={"count": len(members), "deepest": deepest},
            )
        )
    items.sort(key=lambda item: (-item.data["deepest"], -item.data["count"]))
    return ToolOutput(items=items[:MAX_ITEMS])
