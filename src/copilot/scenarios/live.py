"""Read logs from the demo's OpenSearch."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

import httpx

from copilot.config import Settings
from copilot.scenarios.format import LogLine
from copilot.scenarios.leakage import leaks_answer
from copilot.state import TimeWindow

INDEX = "otel-logs-*"
TIME_FIELD = "observedTimestamp"
SERVICE_FIELD = "resource.service.name.keyword"
# OpenSearch returns at most 10,000 rows, so take a random sample. Sampling evenly over time keeps
# the incident and baseline counts comparable.
SAMPLE_PROBLEMS = 10_000
SAMPLE_ROUTINE = 5_000
ROUTINE_LEVELS = ["INFO", "info", "Info", "Information", "information", "DEBUG", "debug", "TRACE"]


def fetch_logs(
    settings: Settings,
    services: Sequence[str],
    window: TimeWindow,
    client: httpx.Client | None = None,
) -> list[LogLine]:
    own = client or httpx.Client(base_url=settings.opensearch_url, timeout=30)
    try:
        routine = {"terms": {"severity.text.keyword": ROUTINE_LEVELS}}
        # Other containers write most of the logs and would use up the sample.
        ours = {"terms": {SERVICE_FIELD: list(services)}}
        problems = {"filter": [ours], "must_not": [routine]}
        rows = _search(own, window, SAMPLE_PROBLEMS, problems)
        rows += _search(own, window, SAMPLE_ROUTINE, {"filter": [ours, routine]})
    finally:
        if client is None:
            own.close()
    known = set(services)
    lines = [line for row in rows if (line := parse_log(row["_source"]))]
    # The demo logs its failure switches by name, which would give the answer away.
    return [line for line in lines if line.service in known and not leaks_answer(line.body)]


def _search(
    client: httpx.Client, window: TimeWindow, size: int, condition: dict[str, list[Any]]
) -> list[dict[str, Any]]:
    period = {
        "range": {
            TIME_FIELD: {"gte": window.baseline_start.isoformat(), "lte": window.end.isoformat()}
        }
    }
    clauses = {**condition, "filter": [period, *condition.get("filter", [])]}
    response = client.post(
        f"/{INDEX}/_search",
        json={
            "size": size,
            "query": {
                "function_score": {
                    "query": {"bool": clauses},
                    "random_score": {"seed": 7, "field": "_seq_no"},
                    # A query of filters scores 0. Multiplying by it would return the oldest rows.
                    "boost_mode": "replace",
                }
            },
        },
    )
    response.raise_for_status()
    hits: list[dict[str, Any]] = response.json()["hits"]["hits"]
    return hits


def parse_log(source: dict[str, Any]) -> LogLine | None:
    """Return None for rows without a service, a time or a message."""
    service = _field(source, "resource", "service.name")
    when = source.get(TIME_FIELD) or source.get("@timestamp")
    body = source.get("body")
    if not (service and when and body):
        return None
    return LogLine(
        ts=datetime.fromisoformat(_trim_nanoseconds(str(when))),
        service=str(service),
        level=str(_field(source, "severity", "text") or "INFO").upper(),
        body=str(body),
        trace_id=source.get("traceId") or None,
    )


def _field(source: dict[str, Any], parent: str, name: str) -> Any:
    """Read `parent.name` whether it is stored nested or as one dotted key."""
    if f"{parent}.{name}" in source:
        return source[f"{parent}.{name}"]
    value: Any = source.get(parent)
    if isinstance(value, dict) and name in value:
        return value[name]
    for part in name.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _trim_nanoseconds(value: str) -> str:
    """Python reads at most six decimal places."""
    value = value.replace("Z", "+00:00")
    head, dot, tail = value.partition(".")
    if not dot:
        return value
    digits = len(tail) - len(tail.lstrip("0123456789"))
    return f"{head}.{tail[: min(digits, 6)]}{tail[digits:]}"
