"""Metric and trace sources: live (Prometheus, Jaeger) or offline (scenario files)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

from copilot.config import Settings
from copilot.scenarios.format import SpanRecord
from copilot.scenarios.loader import load_metrics, load_spans

Series = list[tuple[datetime, float]]

METRICS: dict[str, str] = {
    "request_rate": "requests per second",
    "error_rate": "share of failed requests, 0 to 1",
    "latency_p95_ms": "95th percentile latency in milliseconds",
    "memory_mb": "memory in use, in megabytes",
    "cpu_pct": "CPU use in percent",
    "db_connections": "open connections to the service's database",
}


class MetricsBackend(Protocol):
    def query(self, service: str, metric: str, start: datetime, end: datetime) -> Series: ...


class TraceBackend(Protocol):
    def spans(self, service: str | None, start: datetime, end: datetime) -> list[SpanRecord]: ...

    def trace(self, trace_id: str) -> list[SpanRecord]: ...


class OfflineMetrics:
    """Reads a scenario's `metrics.parquet`."""

    def __init__(self, folder: Path) -> None:
        self._series: dict[tuple[str, str], Series] = defaultdict(list)
        for point in load_metrics(folder):
            self._series[point.service, point.metric].append((point.ts, point.value))
        for series in self._series.values():
            series.sort()

    def query(self, service: str, metric: str, start: datetime, end: datetime) -> Series:
        return [(t, v) for t, v in self._series.get((service, metric), []) if start <= t <= end]


class OfflineTraces:
    """Reads a scenario's `traces.jsonl`."""

    def __init__(self, folder: Path) -> None:
        self._spans = load_spans(folder)

    def spans(self, service: str | None, start: datetime, end: datetime) -> list[SpanRecord]:
        return [
            span
            for span in self._spans
            if start <= span.start <= end and service in (None, span.service)
        ]

    def trace(self, trace_id: str) -> list[SpanRecord]:
        return [span for span in self._spans if span.trace_id == trace_id]


# Metric names used by the OpenTelemetry Demo, release 3.2.0. `SERVICE` is replaced with a name
# from the known service list, so no other text can reach the query. Run
# `python -m copilot.doctor` to check that each one returns data.
_CALLS = 'traces_span_metrics_calls_total{service_name="SERVICE"}[2m]'
_FAILED = 'traces_span_metrics_calls_total{service_name="SERVICE",status_code="STATUS_CODE_ERROR"}'
_LATENCY = 'traces_span_metrics_duration_milliseconds_bucket{service_name="SERVICE"}[2m]'
PROMQL: dict[str, str] = {
    "request_rate": f"sum(rate({_CALLS}))",
    "error_rate": (
        f"(sum(rate({_FAILED}[2m])) or vector(0)) / clamp_min(sum(rate({_CALLS})), 0.000001)"
    ),
    "latency_p95_ms": f"histogram_quantile(0.95, sum by (le) (rate({_LATENCY})))",
    "memory_mb": 'sum(container_memory_usage_total_bytes{container_name="SERVICE"}) / 1048576',
    "cpu_pct": 'sum(container_cpu_utilization_ratio{container_name="SERVICE"})',
}
# The demo reports connections per database server, not per client service.
DB_CONNECTIONS_PROMQL = "sum(postgresql_backends)"
DB_CLIENTS = {"product-catalog", "accounting", "astronomy-db"}


class PrometheusMetrics:
    def __init__(self, client: httpx.Client, step_s: int = 60) -> None:
        self._client = client
        self._step = step_s

    def query(self, service: str, metric: str, start: datetime, end: datetime) -> Series:
        if metric == "db_connections":
            if service not in DB_CLIENTS:
                return []
            promql = DB_CONNECTIONS_PROMQL
        else:
            promql = PROMQL[metric].replace("SERVICE", service)
        response = self._client.get(
            "/api/v1/query_range",
            params={
                "query": promql,
                "start": start.timestamp(),
                "end": end.timestamp(),
                "step": self._step,
            },
        )
        response.raise_for_status()
        result = response.json()["data"]["result"]
        if not result:
            return []
        points = [(datetime.fromtimestamp(float(t), UTC), float(v)) for t, v in result[0]["values"]]
        return [(t, v) for t, v in points if v == v]  # drop NaN


class JaegerTraces:
    """Reads Jaeger 2's query API, version 3. Newer Jaegers no longer have `/api/traces`."""

    def __init__(self, client: httpx.Client, services: Sequence[str], limit: int = 200) -> None:
        self._client = client
        self._services = services
        self._limit = limit

    def spans(self, service: str | None, start: datetime, end: datetime) -> list[SpanRecord]:
        found: dict[tuple[str, str], SpanRecord] = {}
        for name in [service] if service else self._services:
            for span in self._get(
                "/api/v3/traces",
                {
                    "query.service_name": name,
                    "query.start_time_min": _rfc3339(start),
                    "query.start_time_max": _rfc3339(end),
                    "query.search_depth": self._limit,
                },
            ):
                if service in (None, span.service) and start <= span.start <= end:
                    found[span.trace_id, span.span_id] = span
        return list(found.values())

    def trace(self, trace_id: str) -> list[SpanRecord]:
        return self._get(f"/api/v3/traces/{trace_id}", {})

    def _get(self, path: str, params: dict[str, Any]) -> list[SpanRecord]:
        response = self._client.get(path, params=params)
        if response.status_code == httpx.codes.NOT_FOUND and "No traces found" in response.text:
            return []  # any other 404 means the address is wrong, which must not look like silence
        response.raise_for_status()
        return [
            parse_span(span, _attributes(resource["resource"]).get("service.name", ""))
            for resource in response.json()["result"].get("resourceSpans", [])
            for scope in resource.get("scopeSpans", [])
            for span in scope.get("spans", [])
        ]


def _rfc3339(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _attributes(item: dict[str, Any]) -> dict[str, str]:
    """OpenTelemetry stores each value under its type: {"stringValue": "x"}."""
    return {
        entry["key"]: str(next(iter(entry.get("value", {}).values()), ""))
        for entry in item.get("attributes", [])
    }


def parse_span(span: dict[str, Any], service: str) -> SpanRecord:
    """Read one span in OpenTelemetry's JSON format."""
    status = span.get("status", {})
    message = status.get("message", "")
    for event in span.get("events", []):
        message = message or _attributes(event).get("exception.message", "")
    start = int(span["startTimeUnixNano"])
    return SpanRecord(
        trace_id=span["traceId"],
        span_id=span["spanId"],
        parent_id=span.get("parentSpanId") or None,
        service=service,
        operation=span["name"],
        start=datetime.fromtimestamp(start / 1_000_000_000, UTC),
        duration_ms=(int(span["endTimeUnixNano"]) - start) / 1_000_000,
        error=status.get("code") in (2, "STATUS_CODE_ERROR"),
        message=message,
    )


def live_backends(
    settings: Settings, services: Sequence[str]
) -> tuple[PrometheusMetrics, JaegerTraces]:
    timeout = settings.db_timeout_s
    prometheus = httpx.Client(base_url=settings.prometheus_url, timeout=timeout)
    jaeger = httpx.Client(base_url=settings.jaeger_url, timeout=timeout)
    return PrometheusMetrics(prometheus), JaegerTraces(jaeger, services)
