"""Generate the synthetic benchmark: `python -m evals.synthetic`.

These scenarios are simulated, not recorded. They exercise the whole system and the scoring, but
scores on them must not be presented as results on real failures. Their ids start with `syn-`;
scenarios recorded from the OpenTelemetry Demo start with `otel-`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from copilot.config import Settings
from copilot.scenarios.format import Topology
from copilot.scenarios.leakage import find_leaks
from copilot.scenarios.loader import load_past_incidents, load_topology
from copilot.state import FaultType

SEED = 20261224
FAULTS, NO_FAULT, HOLDOUT, HOLDOUT_NO_FAULT = 45, 5, 15, 2
BEFORE_MIN, AFTER_MIN = 65, 5
QUEUE_CONSUMERS = ("accounting", "fraud-detection")
POOLED = ("accounting", "cart", "checkout", "frontend", "product-catalog", "recommendation")
DB_CLIENTS = ("accounting", "cart", "product-catalog")

# requests/s, p95 ms, memory MB, CPU %
NORMAL: dict[str, tuple[float, float, float, float]] = {
    "frontend": (42, 120, 310, 34),
    "checkout": (4, 180, 90, 12),
    "cart": (18, 25, 140, 15),
    "payment": (4, 45, 120, 8),
    "product-catalog": (38, 20, 60, 14),
    "recommendation": (12, 70, 210, 22),
    "ad": (14, 30, 380, 16),
    "currency": (22, 10, 30, 6),
    "shipping": (8, 40, 40, 7),
    "quote": (8, 18, 70, 6),
    "email": (4, 60, 110, 5),
    "accounting": (4, 35, 190, 9),
    "fraud-detection": (4, 40, 330, 10),
}
OPERATIONS = {
    "frontend": "GET /api",
    "checkout": "PlaceOrder",
    "cart": "GetCart",
    "payment": "Charge",
    "product-catalog": "GetProduct",
    "recommendation": "ListRecommendations",
    "ad": "GetAds",
    "currency": "Convert",
    "shipping": "GetQuote",
    "quote": "calculate-quote",
    "email": "send_order_confirmation",
    "accounting": "process order",
    "fraud-detection": "check order",
}
ROUTINE_LOGS = (
    ("INFO", "handled {op} in {ms} ms"),
    ("INFO", "health check ok, uptime {n} s"),
    ("DEBUG", "cache hit ratio {pct}% over {n} lookups"),
)
OCCASIONAL_LOGS = (
    ("WARN", "slow client connection from 10.0.{b}.{c}:{port}, closed after {ms} ms"),
    ("ERROR", "request rejected: bad input for {op} from session {hex}"),
)
CODE_ERRORS = (
    "Unhandled exception in {op}: TypeError: Cannot read properties of undefined (reading 'units')",
    "{op} failed: KeyError: 'region_code' while building the response",
    "panic recovered in {op}: invalid memory address or nil pointer dereference",
    "NullReferenceException in {op}: Object reference not set, order {hex}",
)
SETTING_ERRORS = (
    (
        "Changed the upstream endpoint",
        "{op} failed: dial tcp: lookup gateway-v2.internal: no such host",
    ),
    ("Rotated a service credential", "{op} failed: authentication failed for client {name}"),
    ("Updated request limits", "{op} rejected: invalid value for MAX_ITEMS: '-1'"),
    ("Cleaned up environment settings", "{op} failed: missing required setting LOCALE_PATH"),
)
MEMORY_LOGS = (
    ("WARN", "garbage collection paused the process for {ms} ms, heap usage {pct}%"),
    ("WARN", "heap usage {pct}% after collection, {n} MB retained"),
)
POOL_LOGS = (
    ("ERROR", "{op} failed: timeout waiting for a free connection, pool size {n} in use {n}"),
    ("WARN", "connection pool is full, {n} requests waiting"),
)
HARMLESS = (
    ("deployment", "Dependency updates, no functional change"),
    ("deployment", "Improved log messages"),
    ("config", "Adjusted dashboard labels"),
    ("config", "Raised log retention to 14 days"),
)


def _callers(topology: Topology, service: str, depth: int = 2) -> dict[str, int]:
    """Services that call `service`, directly or through others, with their distance."""
    found: dict[str, int] = {}
    level = {service}
    for hops in range(1, depth + 1):
        level = {
            s.name for s in topology.services if level & set(s.depends_on) and s.name not in found
        }
        found |= dict.fromkeys(level, hops)
    return found


class Builder:
    """Builds one scenario."""

    def __init__(
        self, rng: random.Random, topology: Topology, service: str | None, fault: FaultType
    ) -> None:
        self.rng = rng
        self.topology = topology
        self.service = service
        self.fault = fault
        self.names = [s.name for s in topology.services]
        self.depends = {s.name: s.depends_on for s in topology.services}
        day = datetime(2026, 9, 1, tzinfo=UTC) + timedelta(days=rng.randrange(90))
        self.alert_at = day + timedelta(minutes=rng.randrange(120, 1300))
        lead = rng.randint(24, 28) if fault == FaultType.MEMORY_LEAK else rng.randint(4, 12)
        self.onset = self.alert_at - timedelta(minutes=lead)
        self.start = self.alert_at - timedelta(minutes=BEFORE_MIN)
        self.end = self.alert_at + timedelta(minutes=AFTER_MIN)
        self.victims = _callers(topology, service) if service else {}
        self.code_error = rng.choice(CODE_ERRORS)
        self.setting, self.setting_error = rng.choice(SETTING_ERRORS)

    def _text(self, template: str, service: str) -> str:
        rng = self.rng
        return template.format(
            op=OPERATIONS[service],
            name=service,
            ms=rng.randint(3, 900),
            n=rng.randint(20, 4000),
            pct=rng.randint(80, 97),
            b=rng.randint(0, 9),
            c=rng.randint(1, 250),
            port=rng.randint(30000, 60000),
            hex=f"{rng.getrandbits(64):016x}",
        )

    def _time(self, after: datetime, before: datetime) -> datetime:
        seconds = (before - after).total_seconds()
        return after + timedelta(seconds=round(self.rng.uniform(0, seconds), 3))

    # --- Metrics ------------------------------------------------------------

    def _effects(self) -> dict[tuple[str, str], Callable[[float], float]]:
        """Map (service, metric) to a function of progress through the fault, 0 to 1."""
        effects: dict[tuple[str, str], Callable[[float], float]] = {}
        if self.service is None:
            return effects
        rng, service, fault = self.rng, self.service, self.fault
        _, latency, memory, _ = NORMAL[service]
        severity = rng.uniform(0.8, 1.2)

        def step(size: float) -> Callable[[float], float]:
            return lambda progress: size * min(1.0, progress * 12)

        slow = 0.0
        if fault in (FaultType.BAD_DEPLOYMENT, FaultType.MISCONFIGURATION):
            errors = 0.4 * severity
            effects[service, "error_rate"] = step(errors)
        elif fault == FaultType.MEMORY_LEAK:
            errors = 0.03
            size = max(150.0, memory * 1.8) * severity
            effects[service, "memory_mb"] = lambda progress: size * progress
            slow = latency * 3 + 250
            effects[service, "latency_p95_ms"] = lambda p: slow * max(0.0, p - 0.5) * 2
        elif fault == FaultType.CONNECTION_POOL_EXHAUSTION:
            errors = 0.15 * severity
            slow = latency * 8 + 700
            effects[service, "error_rate"] = step(errors)
            effects[service, "latency_p95_ms"] = step(slow)
            if service in DB_CLIENTS:
                effects[service, "db_connections"] = step(80)
        else:
            errors = 0.2 * severity
            slow = 4000 * severity
            effects[service, "error_rate"] = step(0.03)
            effects[service, "latency_p95_ms"] = step(slow)
        for victim, hops in self.victims.items():
            effects[victim, "error_rate"] = step(errors * 0.6 / hops)
            if slow and fault != FaultType.MEMORY_LEAK:
                effects[victim, "latency_p95_ms"] = step(slow * 0.8 / hops)
        return effects

    def metrics(self) -> pa.Table:
        rng = self.rng
        effects = self._effects()
        columns: dict[str, list[Any]] = defaultdict(list)
        minutes = BEFORE_MIN + AFTER_MIN
        span = (self.end - self.onset).total_seconds()
        for service in self.names:
            rate, latency, memory, cpu = NORMAL[service]
            normal = {
                "request_rate": rate,
                "error_rate": 0.004,
                "latency_p95_ms": latency,
                "memory_mb": memory,
                "cpu_pct": cpu,
            }
            if service in DB_CLIENTS:
                normal["db_connections"] = 20.0
            phase = rng.uniform(0, 6)
            for metric, level in normal.items():
                noise = 0.015 if metric == "memory_mb" else 0.06
                effect = effects.get((service, metric))
                for minute in range(minutes + 1):
                    ts = self.start + timedelta(minutes=minute)
                    value = level * (1 + rng.gauss(0, noise) + 0.03 * math.sin(phase + minute / 9))
                    if effect and ts >= self.onset:
                        value += effect((ts - self.onset).total_seconds() / span)
                    if metric == "error_rate":
                        value = min(1.0, max(0.0, value))
                    columns["ts"].append(ts)
                    columns["service"].append(service)
                    columns["metric"].append(metric)
                    columns["value"].append(round(value, 4))
        if self.service is None:
            self._add_blip(columns)
        return pa.table(dict(columns))

    def _add_blip(self, columns: dict[str, list[Any]]) -> None:
        """One bad minute that explains why the alert fired."""
        at = self.alert_at - timedelta(minutes=1)
        for i, (ts, service, metric) in enumerate(
            zip(columns["ts"], columns["service"], columns["metric"], strict=True)
        ):
            if (ts, service, metric) == (at, "frontend", "error_rate"):
                columns["value"][i] = 0.06

    # --- Logs ---------------------------------------------------------------

    def logs(self) -> list[dict[str, Any]]:
        rng = self.rng
        rows = []

        def add(
            service: str, level: str, template: str, count: int, since: datetime | None = None
        ) -> None:
            for _ in range(count):
                rows.append(
                    {
                        "ts": self._time(since or self.start, self.end).isoformat(),
                        "service": service,
                        "level": level,
                        "body": self._text(template, service),
                    }
                )

        for service in self.names:
            for level, template in ROUTINE_LOGS:
                add(service, level, template, rng.randint(4, 7))
            level, template = rng.choice(OCCASIONAL_LOGS)
            add(service, level, template, rng.randint(2, 5))
        if self.service:
            self._fault_logs(add)
        rows.sort(key=lambda row: row["ts"])
        return rows

    def _fault_logs(self, add: Callable[..., None]) -> None:
        rng, service = self.rng, self.service
        assert service
        waits = False
        if self.fault == FaultType.BAD_DEPLOYMENT:
            add(service, "ERROR", self.code_error, rng.randint(15, 30), self.onset)
        elif self.fault == FaultType.MISCONFIGURATION:
            add(service, "ERROR", self.setting_error, rng.randint(15, 30), self.onset)
        elif self.fault == FaultType.MEMORY_LEAK:
            middle = self.onset + (self.end - self.onset) / 3
            for level, template in MEMORY_LOGS:
                add(service, level, template, rng.randint(5, 10), middle)
        elif self.fault == FaultType.CONNECTION_POOL_EXHAUSTION:
            waits = True
            for level, template in POOL_LOGS:
                add(service, level, template, rng.randint(8, 16), self.onset)
        else:
            waits = True
            add(
                service,
                "WARN",
                "{op} took {ms}0 ms, queue depth {n}",
                rng.randint(4, 8),
                self.onset,
            )
        for victim, hops in self.victims.items():
            if self.fault == FaultType.MEMORY_LEAK and hops > 1:
                continue
            via = self._next_hop(victim)
            problem = "deadline exceeded" if waits else "code = Internal"
            if self.fault == FaultType.MEMORY_LEAK:
                problem = "slow response"
            template = f"{{op}} failed: rpc error calling {via}: {problem}"
            add(victim, "ERROR", template, max(3, rng.randint(8, 18) // hops), self.onset)

    def _next_hop(self, victim: str) -> str:
        """The dependency through which `victim` reaches the faulty service."""
        assert self.service
        if self.service in self.depends[victim]:
            return self.service
        return next(d for d in self.depends[victim] if self.victims.get(d) == 1)

    # --- Traces -------------------------------------------------------------

    def traces(self) -> list[dict[str, Any]]:
        rng = self.rng
        rows: list[dict[str, Any]] = []
        entries = ["frontend"] * 5 + list(QUEUE_CONSUMERS)
        for number in range(70):
            entry = rng.choice(entries)
            if self.service and number % 3 == 0:
                entry = self.service if self.service in QUEUE_CONSUMERS else "frontend"
            path = self._path(entry, towards=self.service if number % 3 == 0 else None)
            recent = number % 2 == 0
            after = self.alert_at - timedelta(minutes=30) if recent else self.start
            before = self.end if recent else self.alert_at - timedelta(minutes=35)
            rows += self._trace(path, self._time(after, before))
        rows.sort(key=lambda row: (row["start"], row["span_id"]))
        return rows

    def _path(self, entry: str, towards: str | None) -> list[str]:
        """A chain of calls from the entry service, passing through `towards` if possible."""
        path = [entry]
        while True:
            choices = [d for d in self.depends[path[-1]] if d in NORMAL]
            if towards in path:
                towards = None
            if towards:
                choices = [d for d in choices if d == towards or d in self.victims]
            if not choices or (towards is None and self.rng.random() < 0.3):
                return path
            path.append(self.rng.choice(choices))

    def _trace(self, path: list[str], start: datetime) -> list[dict[str, Any]]:
        rng = self.rng
        trace_id = f"{rng.getrandbits(128):032x}"
        hit = bool(self.service in path and start >= self.onset and rng.random() < 0.75)
        depth = path.index(self.service) if hit and self.service else -1
        error, extra, message = self._trace_effect(start) if hit else (False, 0.0, "")
        spans: list[dict[str, Any]] = []
        parent = None
        for level, service in enumerate(path):
            own = NORMAL[service][1] * rng.uniform(0.4, 1.1) + 5 * (len(path) - level)
            involved = 0 <= level <= depth
            span_id = f"{rng.getrandbits(64):016x}"
            spans.append(
                {
                    "trace_id": trace_id,
                    "span_id": span_id,
                    "parent_id": parent,
                    "service": service,
                    "operation": OPERATIONS[service],
                    "start": (start + timedelta(milliseconds=level * 2)).isoformat(),
                    "duration_ms": round(own + (extra if involved else 0), 2),
                    "error": error and involved,
                    "message": message if error and level == depth else "",
                }
            )
            parent = span_id
        return spans

    def _trace_effect(self, at: datetime) -> tuple[bool, float, str]:
        assert self.service
        if self.fault == FaultType.BAD_DEPLOYMENT:
            return True, 0.0, self._text(self.code_error, self.service)
        if self.fault == FaultType.MISCONFIGURATION:
            return True, 0.0, self._text(self.setting_error, self.service)
        if self.fault == FaultType.CONNECTION_POOL_EXHAUSTION:
            return True, 900.0, "timeout waiting for a free connection"
        if self.fault == FaultType.DEPENDENCY_TIMEOUT:
            return False, self.rng.uniform(3000, 5000), ""
        late = (at - self.onset) / (self.end - self.onset) > 0.6
        return False, 600.0 if late else 0.0, ""

    # --- Changes, alert and truth -------------------------------------------

    def changes(self) -> list[dict[str, Any]]:
        rng = self.rng
        rows = []

        def add(kind: str, service: str, at: datetime, description: str) -> None:
            version = f"v1.{rng.randint(2, 40)}.{rng.randint(0, 9)}" if kind == "deployment" else ""
            rows.append(
                {
                    "kind": kind,
                    "service": service,
                    "at": at.replace(microsecond=0).isoformat(),
                    "version": version,
                    "description": description,
                }
            )

        just_before = self.onset - timedelta(seconds=rng.randint(20, 150))
        if self.fault == FaultType.BAD_DEPLOYMENT and self.service:
            add("deployment", self.service, just_before, "New release with feature work")
        elif self.fault == FaultType.MISCONFIGURATION and self.service:
            add("config", self.service, just_before, self.setting)
        others = [name for name in self.names if name != self.service]
        for _ in range(rng.randint(1, 3)):
            kind, description = rng.choice(HARMLESS)
            at = self._time(self.alert_at - timedelta(minutes=29), self.alert_at)
            add(kind, rng.choice(others), at, description)
        rows.sort(key=lambda row: row["at"])
        return [{"id": f"c{number}", **row} for number, row in enumerate(rows, start=1)]

    def alert(self) -> dict[str, Any]:
        if self.service is None:
            title, service = "Error rate above threshold on frontend", "frontend"
            text = "frontend error rate crossed 5% for one evaluation period."
        else:
            candidates = sorted(self.victims, key=lambda name: self.victims[name])
            on_victim = bool(candidates) and self.rng.random() < 0.7
            service = self.rng.choice(candidates) if on_victim else self.service
            if self.fault == FaultType.MEMORY_LEAK:
                service = self.service
                title = f"High latency on {service}"
                text = f"{service} p95 latency is well above its normal range."
            elif self.fault == FaultType.DEPENDENCY_TIMEOUT:
                title = f"High latency on {service}"
                text = f"Requests to {service} are slow and some fail."
            else:
                title = f"High error rate on {service}"
                text = f"The share of failed requests on {service} is well above normal."
        return {
            "title": title,
            "service": service,
            "description": text,
            "severity": "critical" if self.service else "warning",
            "starts_at": self.alert_at.isoformat(),
        }

    def truth(self) -> dict[str, Any]:
        explanations = {
            FaultType.BAD_DEPLOYMENT: "A new release of {s} raises an unhandled error.",
            FaultType.MISCONFIGURATION: "A configuration change broke {s}: {c}.",
            FaultType.MEMORY_LEAK: "{s} leaks memory until garbage collection slows it down.",
            FaultType.CONNECTION_POOL_EXHAUSTION: "{s} used up its connection pool.",
            FaultType.DEPENDENCY_TIMEOUT: "{s} responds so slowly that its callers time out.",
            FaultType.NONE: "No fault. One short spike crossed the alert threshold.",
        }
        text = explanations[self.fault].format(s=self.service, c=self.setting)
        return {"service": self.service, "fault_type": self.fault.value, "explanation": text}

    def write(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(self.metrics(), folder / "metrics.parquet", compression="zstd")
        _write_lines(folder / "logs.jsonl", self.logs())
        _write_lines(folder / "traces.jsonl", self.traces())
        for name, value in (
            ("changes", self.changes()),
            ("alert", self.alert()),
            ("truth", self.truth()),
        ):
            text = json.dumps(value, indent=2) + "\n"
            (folder / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


def _write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")


def plan(topology: Topology, used: set[tuple[str, str]]) -> list[tuple[str | None, FaultType, str]]:
    """Choose (service, fault, split). No pair repeats, so dev and holdout never share one."""
    pairs = []
    for service in topology.services:
        name = service.name
        faults = [FaultType.BAD_DEPLOYMENT, FaultType.MISCONFIGURATION, FaultType.MEMORY_LEAK]
        if name in POOLED:
            faults.append(FaultType.CONNECTION_POOL_EXHAUSTION)
        if _callers(topology, name):
            faults.append(FaultType.DEPENDENCY_TIMEOUT)
        pairs += [(name, fault) for fault in faults if (name, fault.value) not in used]
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    holdout_faults = HOLDOUT - HOLDOUT_NO_FAULT
    chosen: list[tuple[str | None, FaultType, str]] = [
        (name, fault, "holdout" if i < holdout_faults else "dev")
        for i, (name, fault) in enumerate(pairs[:FAULTS])
    ]
    chosen += [
        (None, FaultType.NONE, "holdout" if i < HOLDOUT_NO_FAULT else "dev")
        for i in range(NO_FAULT)
    ]
    rng.shuffle(chosen)
    return chosen


def generate(settings: Settings, out: Path) -> int:
    """Write every scenario and replace earlier synthetic ones. Recorded scenarios stay."""
    topology = load_topology(settings.seed_dir)
    used = {(i.service, i.fault_type) for i in load_past_incidents(settings.seed_dir)}
    scenarios = plan(topology, used)
    for old in out.glob("*/syn-*"):
        shutil.rmtree(old)
    for number, (service, fault, split) in enumerate(scenarios, start=1):
        folder = out / split / f"syn-{number:03d}"
        Builder(random.Random(SEED * 1000 + number), topology, service, fault).write(folder)
        if leaks := find_leaks(folder):
            raise RuntimeError(f"{folder.name} leaks its answer: {leaks[:3]}")
    return len(scenarios)


def main() -> None:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Generate the synthetic scenarios")
    parser.add_argument("--out", type=Path, default=settings.scenarios_dir)
    args = parser.parse_args()
    print(f"Wrote {generate(settings, args.out)} synthetic scenarios to {args.out}")


if __name__ == "__main__":
    main()
