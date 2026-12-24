"""Metrics server: `get_metric`."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise

from copilot.state import Evidence
from copilot.tools.backends import METRICS, Series
from copilot.tools.base import (
    ALL,
    MAX_ITEMS,
    ToolContext,
    ToolInputError,
    ToolItem,
    ToolOutput,
    check_service,
    clamp_window,
)

MAX_POINTS = 12
# Changes smaller than this are noise, whatever the ratio says.
MIN_CHANGE = {
    "request_rate": 1.0,
    "error_rate": 0.02,
    "latency_p95_ms": 30.0,
    "memory_mb": 40.0,
    "cpu_pct": 10.0,
    "db_connections": 5.0,
}


@dataclass(frozen=True)
class Analysis:
    baseline: float
    peak: float
    last: float
    onset: datetime | None
    score: float
    steady_climb: bool

    @property
    def abnormal(self) -> bool:
        return self.onset is not None


def analyse(metric: str, baseline: Series, incident: Series) -> Analysis:
    """Compare the incident window with the baseline before it."""
    before = [v for _, v in baseline] or [incident[0][1]]
    mean = statistics.fmean(before)
    spread = statistics.pstdev(before)
    margin = max(4 * spread, 0.25 * abs(mean), MIN_CHANGE[metric])
    values = [v for _, v in incident]
    peak = max(values, key=lambda v: abs(v - mean))
    # Two points in a row, so one spike doesn't count as the start.
    onset = next(
        (
            t
            for (t, v), (_, following) in pairwise(incident)
            if abs(v - mean) > margin and abs(following - mean) > margin
        ),
        None,
    )
    return Analysis(
        baseline=mean,
        peak=peak,
        last=values[-1],
        onset=onset,
        score=abs(peak - mean) / margin,
        steady_climb=_climbs(values, margin),
    )


def _climbs(values: list[float], margin: float) -> bool:
    """True for a gradual rise through the window, as a leak shows, not a sudden jump."""
    if len(values) < 8 or values[-1] - values[0] < margin:
        return False
    quarter = len(values) // 4
    means = [statistics.fmean(values[i * quarter : (i + 1) * quarter]) for i in range(4)]
    steps = [b - a for a, b in pairwise(means)]
    return all(step > 0 for step in steps) and max(steps) < 0.7 * sum(steps)


def _number(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 10 else f"{value:.0f}"


def _describe(service: str, metric: str, a: Analysis) -> str:
    text = f"{service} {metric}: baseline {_number(a.baseline)}, "
    if not a.onset:
        return f"{text}no abnormal change (most extreme {_number(a.peak)})"
    direction = "peak" if a.peak > a.baseline else "low"
    text += f"{direction} {_number(a.peak)}, abnormal since {a.onset:%H:%M} UTC"
    return f"{text}, climbing steadily" if a.steady_climb else text


def metric_item(ctx: ToolContext, service: str, metric: str, minutes: int) -> ToolItem | None:
    window = ctx.window
    start = window.alert_at - timedelta(minutes=minutes)
    series = ctx.metrics.query(service, metric, window.baseline_start, window.end)
    incident = [(t, v) for t, v in series if t >= start]
    if not incident:
        return None
    result = analyse(metric, [(t, v) for t, v in series if t < window.start], incident)
    step = max(1, -(-len(incident) // MAX_POINTS))
    return ToolItem(
        evidence=Evidence(
            id=f"metric/{service}/{metric}/{minutes}",
            source="metrics",
            summary=_describe(service, metric, result),
            reference={"service": service, "metric": metric, "window_minutes": minutes},
        ),
        data={
            "unit": METRICS[metric],
            "abnormal": result.abnormal,
            "score": round(result.score, 1),
            "points": [[f"{t:%H:%M}", round(v, 3)] for t, v in incident[::step]],
        },
    )


def get_metric(ctx: ToolContext, service: str, metric: str, window: int = 30) -> ToolOutput:
    """Compare a metric around the alert with the period before it.

    service: a service name, or "all" to find which services are abnormal.
    metric: request_rate, error_rate, latency_p95_ms, memory_mb, cpu_pct, db_connections, or "all".
    window: minutes to look back from the alert, 5 to 30.
    Results are sorted with the most abnormal first.
    """
    if metric != ALL and metric not in METRICS:
        raise ToolInputError(f"Unknown metric {metric!r}. Known: {', '.join(METRICS)}, all")
    services = ctx.services if service == ALL else (check_service(ctx, service),)
    metrics = tuple(METRICS) if metric == ALL else (metric,)
    minutes = clamp_window(ctx, window)
    items = [
        item
        for name in services
        for kind in metrics
        if (item := metric_item(ctx, name, kind, minutes))
    ]
    if not items:
        return ToolOutput(note=f"No {metric} data for {service} in this period.")
    items.sort(key=lambda item: (not item.data["abnormal"], -item.data["score"]))
    abnormal = sum(item.data["abnormal"] for item in items)
    shown = items[:MAX_ITEMS]
    if len(services) > 1 or len(metrics) > 1:
        for item in shown:
            item.data.pop("points")
    note = f"{abnormal} of {len(items)} series are abnormal; showing {len(shown)}."
    return ToolOutput(items=shown, note=note)
