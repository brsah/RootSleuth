"""Metrics server: `get_metric`."""

from __future__ import annotations

import math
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
# Below this, one failed request can make a whole minute look broken, so failures are counted.
QUIET_REQUESTS_PER_MIN = 30.0
# Requests needed after the start before a quiet service counts as failing.
MIN_REQUESTS = 5.0
# How much better "healthy, then failing" must fit than "the same all along" (log likelihood).
MIN_GAIN = 6.0
# A slow leak in a small service never reaches MIN_CHANGE, so a steady climb counts from here.
CLIMB_SHARE = 0.2
CLIMB_MB = 10.0
CLIMB_POINTS = 20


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


def find_slow_climb(baseline: Series, incident: Series) -> Analysis | None:
    """Memory that keeps climbing above anything seen before, although by few megabytes."""
    if min(len(baseline), len(incident)) < CLIMB_POINTS:
        return None
    usual = statistics.median(v for _, v in baseline)
    highest = max(v for _, v in baseline)
    values = [v for _, v in incident]
    size = len(values) // 5
    # Medians, so a short spike or a small drop after garbage collection doesn't matter.
    levels = [statistics.median(values[i * size : (i + 1) * size]) for i in range(5)]
    rises = sum(b > a for a, b in pairwise(levels))
    margin = max(CLIMB_SHARE * usual, CLIMB_MB)
    if rises < 3 or levels[-1] <= highest or levels[-1] - usual < margin:
        return None
    onset = None
    for at, value in reversed(incident):
        if value <= highest:
            break
        onset = at
    if onset is None:
        return None
    return Analysis(
        baseline=usual,
        peak=max(values),
        last=values[-1],
        onset=onset,
        score=(levels[-1] - usual) / margin,
        steady_climb=True,
    )


@dataclass(frozen=True)
class _Minute:
    at: datetime
    failed: float
    requests: float


def _fit(failed: float, requests: float) -> float:
    """Log likelihood of this many failures if every request fails with the same chance."""
    if requests <= 0:
        return 0.0
    rate = min(max(failed / requests, 1e-4), 1 - 1e-4)
    return failed * math.log(rate) + (requests - failed) * math.log(1 - rate)


def analyse_quiet_errors(baseline: Series, incident: Series, requests: Series) -> Analysis:
    """Error rate of a service with few requests, weighing each minute by its requests.

    The start is the minute that best splits the requests into a healthy and a failing part.
    """
    per_minute = {t: v * 60 for t, v in requests}
    minutes = [
        _Minute(t, min(v, 1.0) * per_minute.get(t, 0.0), per_minute.get(t, 0.0))
        for t, v in [*baseline, *incident]
    ]
    total = sum(m.requests for m in minutes)
    all_failed = sum(m.failed for m in minutes)
    unchanged = _fit(all_failed, total)
    before = failed_before = 0.0
    best, onset = MIN_GAIN, None
    healthy = peak = all_failed / total if total else 0.0
    for minute in minutes:
        after, failed_after = total - before, all_failed - failed_before
        if minute.at >= incident[0][0] and minute.failed > 0 and after >= MIN_REQUESTS:
            usual = failed_before / before if before else 0.0
            now = failed_after / after
            gain = _fit(failed_before, before) + _fit(failed_after, after) - unchanged
            if now > usual + MIN_CHANGE["error_rate"] and gain > best:
                best, onset, healthy, peak = gain, minute.at, usual, now
        before += minute.requests
        failed_before += minute.failed
    margin = max(0.25 * healthy, MIN_CHANGE["error_rate"])
    return Analysis(
        baseline=healthy,
        peak=peak,
        last=incident[-1][1],
        onset=onset,
        score=abs(peak - healthy) / margin,
        steady_climb=False,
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
    baseline = [(t, v) for t, v in series if t < window.start]
    summary_note = ""
    requests = (
        ctx.metrics.query(service, "request_rate", window.baseline_start, window.end)
        if metric == "error_rate"
        else []
    )
    per_minute = statistics.fmean(v for _, v in requests) * 60 if requests else math.inf
    if per_minute < QUIET_REQUESTS_PER_MIN:
        result = analyse_quiet_errors(baseline, incident, requests)
        summary_note = f" (only about {per_minute:.0f} requests a minute, so times are approximate)"
    else:
        result = analyse(metric, baseline, incident)
        if metric == "memory_mb" and not result.abnormal:
            result = find_slow_climb(baseline, incident) or result
    step = max(1, -(-len(incident) // MAX_POINTS))
    return ToolItem(
        evidence=Evidence(
            id=f"metric/{service}/{metric}/{minutes}",
            source="metrics",
            summary=_describe(service, metric, result) + summary_note,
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
