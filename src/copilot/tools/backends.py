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
    """Reads Jaeger's query API."""

    def __init__(self, client: httpx.Client, services: Sequence[str], limit: int = 200) -> None:
        self._client = client
        self._services = services
        self._limit = limit

    def spans(self, service: str | None, start: datetime, end: datetime) -> list[SpanRecord]:
        found: dict[tuple[str, str], SpanRecord] = {}
        for name in [service] if service else self._services:
            for span in self._get(
                "/api/traces",
                {
                    "service": name,
                    "start": int(start.timestamp() * 1_000_000),
                    "end": int(end.timestamp() * 1_000_000),
                    "limit": self._limit,
                },
            ):
                if service in (None, span.service) and start <= span.start <= end:
                    found[span.trace_id, span.span_id] = span
        return list(found.values())

    def trace(self, trace_id: str) -> list[SpanRecord]:
        return self._get(f"/api/traces/{trace_id}", {})

    def _get(self, path: str, params: dict[str, Any]) -> list[SpanRecord]:
        response = self._client.get(path, params=params)
        if response.status_code == httpx.codes.NOT_FOUND:
            return []
        response.raise_for_status()
        return [
            parse_jaeger_span(span, trace["processes"])
            for trace in response.json().get("data") or []
            for span in trace["spans"]
        ]


def parse_jaeger_span(span: dict[str, Any], processes: dict[str, Any]) -> SpanRecord:
    tags = {tag["key"]: tag["value"] for tag in span.get("tags", [])}
    parent = next(
        (r["spanID"] for r in span.get("references", []) if r.get("refType") == "CHILD_OF"), None
    )
    message = tags.get("otel.status_description") or ""
    for entry in span.get("logs", []):
        fields = {f["key"]: f["value"] for f in entry.get("fields", [])}
        message = message or fields.get("exception.message", "")
    return SpanRecord(
        trace_id=span["traceID"],
        span_id=span["spanID"],
        parent_id=parent,
        service=processes[span["processID"]]["serviceName"],
        operation=span["operationName"],
        start=datetime.fromtimestamp(span["startTime"] / 1_000_000, UTC),
        duration_ms=span["duration"] / 1000,
        error=tags.get("otel.status_code") == "ERROR" or str(tags.get("error")).lower() == "true",
        message=str(message),
    )


def live_backends(
    settings: Settings, services: Sequence[str]
) -> tuple[PrometheusMetrics, JaegerTraces]:
    timeout = settings.db_timeout_s
    prometheus = httpx.Client(base_url=settings.prometheus_url, timeout=timeout)
    jaeger = httpx.Client(base_url=settings.jaeger_url, timeout=timeout)
    return PrometheusMetrics(prometheus), JaegerTraces(jaeger, services)
