"""Evidence server: look up any evidence id again, without writing anything."""

from __future__ import annotations

from copilot.graph import queries
from copilot.state import Evidence
from copilot.tools.backends import METRICS
from copilot.tools.base import (
    ToolContext,
    ToolInputError,
    ToolItem,
    ToolOutput,
    check_service,
    clamp_window,
    shorten,
)
from copilot.tools.knowledge import incident_item, runbook_item
from copilot.tools.logs import log_item
from copilot.tools.metrics import metric_item
from copilot.tools.topology import change_item, get_blast_radius, get_dependencies
from copilot.vector import search
from copilot.vector.models import PastIncidentRow, RunbookChunk

LOG_SAMPLES = 5
MAX_SPANS = 20


def get_evidence(ctx: ToolContext, id: str) -> ToolOutput:
    """Look up the raw data behind an evidence id, such as original log lines or a full trace."""
    kind, _, rest = id.partition("/")
    lookup = {
        "metric": _metric,
        "log": _log,
        "trace": _trace,
        "change": _change,
        "deps": get_dependencies,
        "blast": get_blast_radius,
        "runbook": _runbook,
        "incident": _incident,
    }.get(kind)
    if lookup is None or not rest:
        raise ToolInputError(f"{id!r} is not an evidence id.")
    return lookup(ctx, rest)


def _missing(ref: str) -> ToolOutput:
    return ToolOutput(note=f"No evidence found for {ref!r} in this incident.")


def _row_id(ref: str) -> int:
    if not ref.isdigit():
        raise ToolInputError(f"{ref!r} is not a row id.")
    return int(ref)


def _metric(ctx: ToolContext, ref: str) -> ToolOutput:
    parts = ref.split("/")
    if len(parts) != 3 or parts[1] not in METRICS or not parts[2].isdigit():
        raise ToolInputError(f"{ref!r} is not a metric reference.")
    minutes = clamp_window(ctx, int(parts[2]))
    item = metric_item(ctx, check_service(ctx, parts[0]), parts[1], minutes)
    return ToolOutput(items=[item]) if item else _missing(ref)


def _log(ctx: ToolContext, ref: str) -> ToolOutput:
    row = search.get_log_template(ctx.engine, ctx.scenario_id, _row_id(ref), LOG_SAMPLES)
    if row is None:
        return _missing(ref)
    item = log_item(row)
    item.data["samples"] = [
        f"{line['ts']:%H:%M:%S} [{line['level']}] {shorten(line['body'])}"
        for line in row["samples"]
    ]
    return ToolOutput(items=[item])


def _trace(ctx: ToolContext, ref: str) -> ToolOutput:
    trace_id = ref.split("/")[0]
    spans = sorted(ctx.traces.trace(trace_id), key=lambda span: span.start)
    if not spans:
        return _missing(ref)
    failed = sorted({span.service for span in spans if span.error})
    evidence = Evidence(
        id=f"trace/{ref}",
        source="topology",
        summary=f"Trace with {len(spans)} spans; errors in: {', '.join(failed) or 'none'}",
        reference={"trace_id": trace_id},
    )
    data = {
        "spans": [
            {
                "service": span.service,
                "operation": span.operation,
                "ms": round(span.duration_ms),
                "error": span.error,
                "message": shorten(span.message, 200),
            }
            for span in spans[:MAX_SPANS]
        ]
    }
    return ToolOutput(items=[ToolItem(evidence=evidence, data=data)])


def _change(ctx: ToolContext, ref: str) -> ToolOutput:
    rows = ctx.graph.read(queries.CHANGE_BY_ID, scenario_id=ctx.scenario_id, id=ref)
    return ToolOutput(items=[change_item(ctx, rows[0])]) if rows else _missing(ref)


def _runbook(ctx: ToolContext, ref: str) -> ToolOutput:
    row = search.get_knowledge(ctx.engine, RunbookChunk, _row_id(ref))
    return ToolOutput(items=[runbook_item(row)]) if row else _missing(ref)


def _incident(ctx: ToolContext, ref: str) -> ToolOutput:
    row = search.get_knowledge(ctx.engine, PastIncidentRow, _row_id(ref))
    return ToolOutput(items=[incident_item(row)]) if row else _missing(ref)
