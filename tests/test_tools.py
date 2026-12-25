"""Tool functions, telemetry backends, MCP servers and the MCP client."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from unittest.mock import MagicMock

import httpx
import pytest

from copilot.config import ROOT
from copilot.graph import queries
from copilot.scenarios.format import SpanRecord
from copilot.scenarios.loader import load_alert
from copilot.state import TimeWindow
from copilot.tools.backends import (
    PROMQL,
    JaegerTraces,
    OfflineMetrics,
    OfflineTraces,
    PrometheusMetrics,
    Series,
)
from copilot.tools.base import ToolContext, ToolInputError, shorten
from copilot.tools.client import Toolbox
from copilot.tools.evidence import get_evidence
from copilot.tools.metrics import analyse, get_metric, metric_item
from copilot.tools.server import TOOLS, build_server
from copilot.tools.topology import (
    get_blast_radius,
    get_dependencies,
    get_recent_changes,
    get_trace_problems,
)
from copilot.vector.embeddings import HashEmbedder
from tests.fakes import FakeServers


class FakeMetrics:
    def __init__(self, series: dict[tuple[str, str], Series]) -> None:
        self.series = series

    def query(self, service: str, metric: str, start: datetime, end: datetime) -> Series:
        return [(t, v) for t, v in self.series.get((service, metric), []) if start <= t <= end]


class FakeTraces:
    def __init__(self, spans: list[SpanRecord]) -> None:
        self._spans = spans

    def spans(self, service: str | None, start: datetime, end: datetime) -> list[SpanRecord]:
        return [s for s in self._spans if start <= s.start <= end]

    def trace(self, trace_id: str) -> list[SpanRecord]:
        return [s for s in self._spans if s.trace_id == trace_id]


class FakeGraph:
    def __init__(self, rows: dict[str, list[dict[str, Any]]]) -> None:
        self.rows = rows
        self.params: dict[str, Any] = {}

    def read(self, query: str, **params: Any) -> list[dict[str, Any]]:
        self.params = params
        return self.rows.get(query, [])


def series(window: TimeWindow, before: float, after: list[float]) -> Series:
    minutes = int((window.start - window.baseline_start).total_seconds() / 60)
    points = [(window.baseline_start + timedelta(minutes=i), before) for i in range(minutes)]
    return points + [(window.start + timedelta(minutes=i), v) for i, v in enumerate(after)]


@pytest.fixture
def ctx(window: TimeWindow) -> ToolContext:
    return ToolContext(
        scenario_id="s1",
        system="otel-demo",
        window=window,
        services=("frontend", "checkout", "payment"),
        metrics=FakeMetrics({}),
        traces=FakeTraces([]),
        engine=MagicMock(),
        graph=cast(Any, FakeGraph({})),
        embedder=HashEmbedder(8),
    )


# --- Metrics ------------------------------------------------------------------


def test_a_step_is_abnormal_and_has_a_start(window: TimeWindow) -> None:
    data = series(window, 0.01, [0.01] * 20 + [0.5] * 15)
    before, after = data[:35], data[35:]
    result = analyse("error_rate", before, after)
    assert result.onset == window.start + timedelta(minutes=20)
    assert not result.steady_climb


def test_one_spike_is_not_abnormal(window: TimeWindow) -> None:
    data = series(window, 0.01, [0.01] * 20 + [0.5] + [0.01] * 14)
    assert not analyse("error_rate", data[:35], data[35:]).abnormal


def test_a_leak_climbs_steadily_but_a_jump_does_not(window: TimeWindow) -> None:
    leak = series(window, 100, [100 + 10 * i for i in range(35)])
    jump = series(window, 100, [100] * 17 + [450] * 18)
    assert analyse("memory_mb", leak[:35], leak[35:]).steady_climb
    assert not analyse("memory_mb", jump[:35], jump[35:]).steady_climb


def test_get_metric_puts_abnormal_series_first(ctx: ToolContext) -> None:
    good, bad = series(ctx.window, 0.01, [0.01] * 36), series(ctx.window, 0.01, [0.4] * 36)
    metrics = FakeMetrics({("frontend", "error_rate"): good, ("payment", "error_rate"): bad})
    output = get_metric(replace(ctx, metrics=metrics), "all", "error_rate")
    assert [i.evidence.id for i in output.items] == [
        "metric/payment/error_rate/30",
        "metric/frontend/error_rate/30",
    ]
    assert "abnormal since 11:30 UTC" in output.items[0].evidence.summary
    assert output.note.startswith("1 of 2")


def memory(ctx: ToolContext, incident: list[float]) -> str:
    points = series(ctx.window, 57.0, incident)
    points[20] = (points[20][0], 63.0)  # a short spike before the incident
    metrics = FakeMetrics({("payment", "memory_mb"): points})
    item = get_metric(replace(ctx, metrics=metrics), "payment", "memory_mb").items[0]
    assert item.data["abnormal"] == ("abnormal since" in item.evidence.summary)
    return item.evidence.summary


def test_a_slow_leak_in_a_small_service_is_found(ctx: ToolContext) -> None:
    climb = [57.0] * 6 + [57 + 0.8 * i for i in range(30)]
    climb[20] -= 3  # garbage collection
    summary = memory(ctx, climb)
    assert f"abnormal since {ctx.window.start + timedelta(minutes=14):%H:%M} UTC" in summary
    assert summary.endswith("climbing steadily")


@pytest.mark.parametrize(
    "incident",
    [
        [57 + 0.25 * i for i in range(36)],  # up 15%, as caches do
        [57.0] * 20 + [85.0] * 3 + [57.0] * 13,  # a spike that goes away
        [57.0] * 10 + [72.0] * 26,  # one step to a new level
    ],
)
def test_other_memory_changes_are_not_a_slow_leak(ctx: ToolContext, incident: list[float]) -> None:
    assert "no abnormal change" in memory(ctx, incident)


def test_the_recorded_leak_is_found(ctx: ToolContext) -> None:
    folder = ROOT / "scenarios" / "dev" / "otel-002"
    window = TimeWindow.around(load_alert(folder).starts_at, 30, 5)
    recorded = replace(ctx, window=window, metrics=OfflineMetrics(folder))
    found = metric_item(recorded, "email", "memory_mb", 30)
    assert found
    assert "abnormal since 22:06 UTC, climbing steadily" in found.evidence.summary


def quiet_service(ctx: ToolContext, requests: float, incident: list[float]) -> ToolContext:
    """Payment with a few requests a minute, one of which failed long before the incident."""
    errors = series(ctx.window, 0.0, incident)
    errors[25] = (errors[25][0], 1.0)
    rate = [(t, requests / 60) for t, _ in errors]
    metrics = FakeMetrics({("payment", "error_rate"): errors, ("payment", "request_rate"): rate})
    return replace(ctx, metrics=metrics)


# Minutes without a request show no errors, and one request fails before the real start.
UNEVEN = [0.0] * 20 + [0.5] + [0.0] * 4 + [0.66, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.8, 0.5, 0.8]


def test_the_start_of_errors_is_found_with_few_requests(ctx: ToolContext) -> None:
    quiet = quiet_service(ctx, 6, UNEVEN)
    window = ctx.window
    errors = quiet.metrics.query("payment", "error_rate", window.baseline_start, window.end)
    found = analyse("error_rate", errors[:35], errors[35:])
    assert found.onset == ctx.window.start + timedelta(minutes=30)  # five minutes late

    summary = get_metric(quiet, "payment", "error_rate").items[0].evidence.summary
    assert f"abnormal since {ctx.window.start + timedelta(minutes=25):%H:%M} UTC" in summary
    assert "only about 6 requests a minute" in summary


def test_one_failed_request_is_not_abnormal(ctx: ToolContext) -> None:
    quiet = quiet_service(ctx, 6, [0.0] * 20 + [0.17] + [0.0] * 15)
    item = get_metric(quiet, "payment", "error_rate").items[0]
    assert not item.data["abnormal"]


def test_busy_services_keep_the_per_minute_rule(ctx: ToolContext) -> None:
    busy = quiet_service(ctx, 600, UNEVEN)
    summary = get_metric(busy, "payment", "error_rate").items[0].evidence.summary
    assert "requests a minute" not in summary


def test_a_recorded_quiet_service_starts_failing_after_its_release(ctx: ToolContext) -> None:
    folder = ROOT / "scenarios" / "dev" / "otel-001"
    window = TimeWindow.around(load_alert(folder).starts_at, 30, 5)
    recorded = replace(
        ctx, window=window, metrics=OfflineMetrics(folder), traces=OfflineTraces(folder)
    )
    summary = get_metric(recorded, "payment", "error_rate").items[0].evidence.summary
    assert "abnormal since 22:23 UTC" in summary
    top = get_trace_problems(recorded, "all").items[0].evidence.summary
    assert top.startswith("payment charge: 11 of 19 calls failed")
    assert "11 deepest, first at 22:22:56 UTC" in top


def test_get_metric_reports_missing_data(ctx: ToolContext) -> None:
    assert get_metric(ctx, "payment", "cpu_pct").items == []


@pytest.mark.parametrize(("service", "metric"), [("nope", "cpu_pct"), ("payment", "nope")])
def test_get_metric_rejects_unknown_names(ctx: ToolContext, service: str, metric: str) -> None:
    with pytest.raises(ToolInputError, match="Unknown"):
        get_metric(ctx, service, metric)


# --- Topology -----------------------------------------------------------------


def span(trace: str, name: str, minutes: float, ms: float = 10, **more: Any) -> SpanRecord:
    base = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
    return SpanRecord(
        trace_id=trace,
        span_id=f"{trace}-{name}",
        service=name,
        operation="op",
        start=base + timedelta(minutes=minutes),
        duration_ms=ms,
        **more,
    )


def test_trace_problems_put_the_source_first(ctx: ToolContext) -> None:
    spans = [span("t0", "checkout", -50), span("t0", "payment", -50)]
    for i in range(3):
        trace = f"t{i + 1}"
        spans.append(span(trace, "checkout", -5, error=True))
        spans.append(
            span(trace, "payment", -5, error=True, parent_id=f"{trace}-checkout", message="boom")
        )
    output = get_trace_problems(replace(ctx, traces=FakeTraces(spans)), "all")
    assert output.items[0].evidence.id == "trace/t1/t1-payment"
    assert (
        "payment op: 3 of 3 calls failed, median 10 ms, 3 deepest, first at 11:55:00 UTC: boom"
        in (output.items[0].evidence.summary)
    )
    assert "0 deepest" in output.items[1].evidence.summary


def test_slow_calls_are_compared_with_the_baseline(ctx: ToolContext) -> None:
    spans = [span("a", "payment", -50, ms=500), span("b", "payment", -5, ms=600)]
    context = replace(ctx, traces=FakeTraces(spans))
    assert get_trace_problems(context, "payment").items == []
    spans.append(span("c", "payment", -4, ms=5000))
    assert "slow" in get_trace_problems(context, "payment").items[0].evidence.summary


def test_dependencies_and_blast_radius(ctx: ToolContext) -> None:
    row = {"service": "checkout", "team": "orders"}
    graph = FakeGraph(
        {
            queries.DEPENDENCIES: [
                {**row, "dependency": "payment", "kind": "service", "hops": 1},
                {**row, "dependency": "db", "kind": "database", "hops": 2},
            ],
            queries.BLAST_RADIUS: [{"service": "checkout", "affected": None, "hops": None}],
        }
    )
    context = replace(ctx, graph=cast(Any, graph))
    summary = get_dependencies(context, "checkout").items[0].evidence.summary
    assert summary == "checkout (team orders) depends directly on payment; indirectly on db"
    assert "no services" in get_blast_radius(context, "checkout").items[0].evidence.summary


def test_changes_always_use_the_scenario_of_the_context(ctx: ToolContext) -> None:
    row = {
        "id": "s1:c1",
        "kind": "Deployment",
        "service": "payment",
        "at": "2026-09-01T11:50:00Z",
        "version": "v2",
        "description": "x",
    }
    graph = FakeGraph({queries.RECENT_CHANGES: [row]})
    output = get_recent_changes(replace(ctx, graph=cast(Any, graph)), "all")
    assert graph.params["scenario_id"] == "s1"
    assert graph.params["service"] is None
    assert output.items[0].evidence.summary == (
        "Deployment v2 to payment at 11:50 UTC (10 min before the alert): x"
    )


# --- Evidence -----------------------------------------------------------------


def test_evidence_ids_can_be_looked_up_again(ctx: ToolContext) -> None:
    metrics = FakeMetrics({("payment", "error_rate"): series(ctx.window, 0.01, [0.4] * 36)})
    traces = FakeTraces([span("t1", "payment", -5, error=True)])
    context = replace(ctx, metrics=metrics, traces=traces)
    first = get_metric(context, "payment", "error_rate").items[0].evidence
    assert get_evidence(context, first.id).items[0].evidence == first
    trace = get_trace_problems(context, "all").items[0].evidence
    assert "errors in: payment" in get_evidence(context, trace.id).items[0].evidence.summary


@pytest.mark.parametrize(
    "bad", ["", "nope/1", "metric", "metric/payment", "metric/payment/x/30", "log/1 OR 1=1"]
)
def test_bad_evidence_ids_are_rejected(ctx: ToolContext, bad: str) -> None:
    with pytest.raises(ToolInputError):
        get_evidence(ctx, bad)


# --- Backends -----------------------------------------------------------------


def test_offline_backends_read_a_scenario() -> None:
    folder = ROOT / "scenarios" / "dev"
    folder = next(p for p in sorted(folder.iterdir()) if p.name.startswith("syn-"))
    window = TimeWindow.around(load_alert(folder).starts_at, 30, 5)
    points = OfflineMetrics(folder).query("payment", "memory_mb", window.baseline_start, window.end)
    assert len(points) >= 60
    assert points == sorted(points)
    traces = OfflineTraces(folder)
    found = traces.spans(None, window.baseline_start, window.end)
    assert found
    assert traces.trace(found[0].trace_id)


def test_prometheus_queries_and_drops_nan(window: TimeWindow) -> None:
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        values = [[window.start.timestamp(), "0.5"], [window.end.timestamp(), "NaN"]]
        return httpx.Response(200, json={"data": {"result": [{"values": values}]}})

    backend = PrometheusMetrics(
        httpx.Client(transport=httpx.MockTransport(handle), base_url="http://test")
    )
    assert backend.query("payment", "error_rate", window.start, window.end) == [(window.start, 0.5)]
    assert 'service_name="payment"' in seen[0]["query"]
    assert "SERVICE" not in seen[0]["query"].replace("SERVICE_", "")
    assert backend.query("payment", "db_connections", window.start, window.end) == []
    assert len(seen) == 1
    assert set(PROMQL) | {"db_connections"} == {
        "request_rate",
        "error_rate",
        "latency_p95_ms",
        "memory_mb",
        "cpu_pct",
        "db_connections",
    }


def test_prometheus_errors_are_raised(window: TimeWindow) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(503))
    backend = PrometheusMetrics(httpx.Client(transport=transport, base_url="http://test"))
    with pytest.raises(httpx.HTTPStatusError):
        backend.query("payment", "cpu_pct", window.start, window.end)


def test_jaeger_spans_are_converted(window: TimeWindow) -> None:
    start = int(window.alert_at.timestamp()) * 1_000_000_000
    raw = {
        "traceId": "t1",
        "spanId": "b",
        "parentSpanId": "a",
        "name": "Charge",
        "kind": 2,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(start + 2_500_000),
        "status": {"code": 2},
        "events": [
            {"attributes": [{"key": "exception.message", "value": {"stringValue": "bad card"}}]}
        ],
    }
    fine = {**raw, "spanId": "a", "parentSpanId": "", "status": {}, "events": []}
    name = {"key": "service.name", "value": {"stringValue": "payment"}}
    traces = {
        "resourceSpans": [
            {"resource": {"attributes": [name]}, "scopeSpans": [{"spans": [raw, fine]}]}
        ]
    }

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/jaeger/ui/api/v3/traces/missing":
            return httpx.Response(404, text='{"error":{"message":"No traces found"}}')
        assert request.url.path == "/jaeger/ui/api/v3/traces"
        assert request.url.params["query.start_time_min"].endswith("Z")
        return httpx.Response(200, json={"result": traces})

    client = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://test/jaeger/ui")
    backend = JaegerTraces(client, ["payment", "checkout"])
    bad, good = backend.spans(None, window.start, window.end)  # found twice, kept once
    assert (bad.service, bad.operation, bad.start) == ("payment", "Charge", window.alert_at)
    assert (bad.parent_id, bad.duration_ms) == ("a", 2.5)
    assert (bad.error, bad.message) == (True, "bad card")
    assert (good.parent_id, good.error, good.message) == (None, False, "")
    assert backend.spans("checkout", window.start, window.end) == []
    assert backend.trace("missing") == []


def test_a_wrong_jaeger_address_is_an_error(window: TimeWindow) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(404, text="404 page not found"))
    backend = JaegerTraces(httpx.Client(transport=transport, base_url="http://test"), ["payment"])
    with pytest.raises(httpx.HTTPStatusError):
        backend.spans(None, window.start, window.end)


# --- MCP servers and client -----------------------------------------------------


async def test_schemas_hide_the_context(ctx: ToolContext) -> None:
    servers = {name: build_server(name, ctx) for name in TOOLS}
    async with Toolbox(servers, list(TOOLS)) as toolbox:
        specs = {spec["name"]: spec for spec in toolbox.specs}
    assert len(specs) == 9
    for spec in specs.values():
        assert spec["description"]
        assert not {"ctx", "scenario_id", "system"} & set(spec["input_schema"]["properties"])
    assert set(specs["get_metric"]["input_schema"]["properties"]) == {"service", "metric", "window"}


async def test_an_agent_sees_only_its_own_server(ctx: ToolContext) -> None:
    servers = {name: build_server(name, ctx) for name in TOOLS}
    async with Toolbox(servers, ["logs"]) as toolbox:
        assert [spec["name"] for spec in toolbox.specs] == ["search_logs"]
        result = await toolbox.call("get_dependencies", {"service": "payment"})
        assert "no tool named" in result.text


async def test_wrong_names_come_back_as_a_note(ctx: ToolContext) -> None:
    async with Toolbox({"metrics": build_server("metrics", ctx)}, ["metrics"]) as toolbox:
        result = await toolbox.call("get_metric", {"service": "nope", "metric": "all"})
    assert not result.is_error
    assert "Unknown service" in json.loads(result.text)["note"]


async def test_wrong_arguments_are_not_retried() -> None:
    fake = FakeServers()
    async with Toolbox(fake.build(), ["metrics"]) as toolbox:
        result = await toolbox.call("get_metric", {"wrong": 1})
    assert "validation error" in result.text
    assert result.gap is None
    assert fake.calls["metrics"] == 0


async def test_a_failing_tool_is_tried_three_times_then_skipped() -> None:
    fake = FakeServers(broken=["metrics"])
    async with Toolbox(fake.build(), ["metrics"]) as toolbox:
        result = await toolbox.call("get_metric", {"service": "all"})
        assert fake.calls["metrics"] == 3
        again = await toolbox.call("get_metric", {"service": "all"})
    assert fake.calls["metrics"] == 3
    assert result.gap is not None
    assert again.gap is not None
    assert result.gap.source == "metrics"
    assert "3 attempts" in result.gap.message


async def test_failures_do_not_reveal_connection_details(ctx: ToolContext) -> None:
    graph = MagicMock()
    graph.read.side_effect = RuntimeError("bolt://neo4j:secret@host refused")
    servers = {"topology": build_server("topology", replace(ctx, graph=graph))}
    async with Toolbox(cast(Any, servers), ["topology"]) as toolbox:
        result = await toolbox.call("get_dependencies", {"service": "payment"})
    assert graph.read.call_count == 3
    assert result.gap is not None
    assert "RuntimeError" in result.gap.message
    assert "secret" not in result.gap.message + result.text


def test_shorten_keeps_text_on_one_line() -> None:
    assert shorten("a\n b") == "a b"
    assert len(shorten("x" * 999, 10)) == 10
