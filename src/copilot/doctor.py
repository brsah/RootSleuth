"""Check every connection: `python -m copilot.doctor [--live]`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from sqlalchemy import text

from copilot.config import Settings, load_dotenv
from copilot.graph import queries
from copilot.llm import ollama, openai
from copilot.scenarios.live import fetch_logs
from copilot.services import Services
from copilot.state import TimeWindow
from copilot.tools.backends import PROMQL, live_backends

# Services that always run in the demo, used to test the live queries.
PROBE = "frontend"


def _postgres(services: Services) -> str:
    with services.reader.connect() as connection:
        count = connection.scalar(text("SELECT count(*) FROM log_templates"))
    return f"{count} log patterns loaded"


def _neo4j(services: Services) -> str:
    rows = services.graph.read(queries.LIST_SERVICES, system=services.topology.system)
    if not rows:
        raise RuntimeError("the graph is empty, run `make seed`")
    return f"{len(rows)} services and databases loaded"


def _embeddings(services: Services) -> str:
    return f"{len(services.embedder.embed(['connection refused'])[0])} dimensions"


def _llm(services: Services) -> str:
    if services.settings.llm_provider == "ollama":
        return ollama.check(services.settings)
    if services.settings.llm_provider == "openai":
        return openai.check(services.settings)
    return f"{services.llm.name} (settings only, no request sent)"


def base_checks(services: Services) -> dict[str, Callable[[], str]]:
    return {
        "PostgreSQL": lambda: _postgres(services),
        "Neo4j": lambda: _neo4j(services),
        "Embeddings": lambda: _embeddings(services),
        "LLM": lambda: _llm(services),
    }


def live_checks(services: Services) -> dict[str, Callable[[], str]]:
    settings = services.settings
    metrics, traces = live_backends(settings, services.topology.names)
    end = datetime.now(UTC)
    start = end - timedelta(minutes=15)

    def metric(name: str) -> Callable[[], str]:
        def check() -> str:
            points = metrics.query(PROBE, name, start, end)
            if not points:
                raise RuntimeError(f"no data for {PROBE}; check PROMQL in tools/backends.py")
            return f"{len(points)} points, latest {points[-1][1]:.3g}"

        return check

    def spans() -> str:
        found = traces.spans(PROBE, start, end)
        if not found:
            raise RuntimeError(f"no traces for {PROBE}")
        return f"{len(found)} spans"

    def logs() -> str:
        window = TimeWindow(baseline_start=start, start=start, alert_at=end, end=end)
        lines = fetch_logs(settings, services.topology.names, window)
        if not lines:
            raise RuntimeError("no logs from known services")
        return f"{len(lines)} lines from {len({line.service for line in lines})} services"

    checks: dict[str, Callable[[], str]] = {f"Prometheus {n}": metric(n) for n in PROMQL}
    return {**checks, "Jaeger traces": spans, "OpenSearch logs": logs}


def run(checks: dict[str, Callable[[], str]]) -> bool:
    ok = True
    for name, check in checks.items():
        try:
            print(f"ok    {name}: {check()}")
        except Exception as exc:
            ok = False
            print(f"FAIL  {name}: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Check every connection")
    parser.add_argument("--live", action="store_true", help="also check the demo's telemetry")
    args = parser.parse_args()
    load_dotenv()
    services = Services(Settings.from_env())
    checks = base_checks(services)
    if args.live:
        checks |= live_checks(services)
    ok = run(checks)
    services.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
