"""Copy telemetry from the demo into a scenario folder. Started by `record.py` in a container."""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from copilot.config import Settings
from copilot.scenarios.format import SpanRecord
from copilot.scenarios.leakage import find_leaks, leaks_answer
from copilot.scenarios.live import fetch_logs
from copilot.scenarios.loader import SCENARIO_ID, load_topology
from copilot.state import TimeWindow
from copilot.tools.backends import METRICS, MetricsBackend, live_backends

MAX_TRACES = 400


def metrics_table(backend: MetricsBackend, names: Sequence[str], window: TimeWindow) -> pa.Table:
    rows = [
        {"ts": ts, "service": service, "metric": metric, "value": value}
        for service in names
        for metric in METRICS
        for ts, value in backend.query(service, metric, window.baseline_start, window.end)
    ]
    if not rows:
        raise SystemExit("Prometheus returned no metrics. Run `make doctor-live`.")
    return pa.Table.from_pylist(rows)


def scrub_spans(spans: Sequence[SpanRecord], known: Sequence[str]) -> list[SpanRecord]:
    """Drop spans that name a failure switch, and keep a random sample of whole traces."""
    traces: dict[str, list[SpanRecord]] = defaultdict(list)
    for span in spans:
        if span.service in known and not leaks_answer(f"{span.operation} {span.message}"):
            traces[span.trace_id].append(span)
    kept = random.Random(0).sample(sorted(traces), min(MAX_TRACES, len(traces)))
    return [span for trace_id in kept for span in traces[trace_id]]


def append_lines(path: Path, lines: Sequence[str]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.writelines(f"{line}\n" for line in lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy telemetry into a scenario folder")
    parser.add_argument("id")
    parser.add_argument("split", choices=["dev", "holdout"])
    parser.add_argument("alert_at", type=datetime.fromisoformat)
    parser.add_argument("part", choices=["baseline", "incident", "check"])
    args = parser.parse_args()
    if not SCENARIO_ID.fullmatch(args.id):
        parser.error("use lowercase letters, digits and dashes for the id")
    settings = Settings.from_env()
    folder = settings.scenarios_dir / args.split / args.id
    if args.part == "check":
        if leaks := find_leaks(folder):
            sys.exit(f"{args.id} still leaks its answer: {leaks[:5]}")
        print(f"  {args.id} passed the leakage check")
        return
    names = load_topology(settings.seed_dir).names
    window = TimeWindow.around(args.alert_at, settings.lookback_min, settings.tail_min)
    metrics, traces = live_backends(settings, names)
    if args.part == "baseline":
        spans = traces.spans(None, window.baseline_start, window.start)
    else:
        spans = traces.spans(None, window.start, window.end)
        pq.write_table(metrics_table(metrics, names, window), folder / "metrics.parquet")
        logs = fetch_logs(settings, names, window)
        append_lines(folder / "logs.jsonl", [line.model_dump_json() for line in logs])
    kept = scrub_spans(spans, names)
    if not kept:
        raise SystemExit("Jaeger returned no traces. Run `make doctor-live`.")
    append_lines(folder / "traces.jsonl", [span.model_dump_json() for span in kept])
    print(f"  Saved {args.part}: {len(kept)} spans")


if __name__ == "__main__":
    main()
