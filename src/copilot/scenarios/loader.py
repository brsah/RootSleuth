"""Read scenario and seed files."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from copilot.scenarios.format import (
    Change,
    LogLine,
    MetricPoint,
    PastIncident,
    Runbook,
    Scenario,
    SpanRecord,
    Topology,
)
from copilot.state import Alert

SCENARIO_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
SPLITS = ("dev", "holdout")


class ScenarioNotFound(LookupError):
    pass


def find_scenario(root: Path, scenario_id: str) -> Path:
    """Return a scenario's folder. Rejects ids that could escape `root`."""
    if SCENARIO_ID.fullmatch(scenario_id):
        for split in SPLITS:
            folder = root / split / scenario_id
            if (folder / "alert.json").is_file():
                return folder
    raise ScenarioNotFound(f"No scenario named {scenario_id!r}")


def list_scenarios(root: Path, split: str) -> list[str]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}")
    folder = root / split
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.iterdir() if (p / "alert.json").is_file())


def load_alert(folder: Path) -> Alert:
    return Alert.model_validate_json((folder / "alert.json").read_text(encoding="utf-8"))


def load_changes(path: Path) -> list[Change]:
    if not path.is_file():
        return []
    return [Change.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8"))]


def load_logs(folder: Path) -> list[LogLine]:
    lines = (folder / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    return [LogLine.model_validate_json(line) for line in lines if line]


def load_spans(folder: Path) -> list[SpanRecord]:
    lines = (folder / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    return [SpanRecord.model_validate_json(line) for line in lines if line]


def load_metrics(folder: Path) -> list[MetricPoint]:
    table = pq.read_table(folder / "metrics.parquet")
    return [
        MetricPoint(row["ts"], row["service"], row["metric"], row["value"])
        for row in table.to_pylist()
    ]


def load_scenario(folder: Path) -> Scenario:
    return Scenario(
        id=folder.name,
        alert=load_alert(folder),
        logs=load_logs(folder),
        changes=load_changes(folder / "changes.json"),
    )


def load_topology(seed_dir: Path) -> Topology:
    return Topology.model_validate_json((seed_dir / "topology.json").read_text(encoding="utf-8"))


def load_past_incidents(seed_dir: Path) -> list[PastIncident]:
    rows = json.loads((seed_dir / "past_incidents.json").read_text(encoding="utf-8"))
    return [PastIncident.model_validate(row) for row in rows]


def load_runbooks(seed_dir: Path) -> list[Runbook]:
    """Read Markdown runbooks: a `# Title`, a `Services: a, b` line, then the text."""
    runbooks = []
    for path in sorted((seed_dir / "runbooks").glob("*.md")):
        title = ""
        services: list[str] = []
        body: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not title and line.startswith("# "):
                title = line[2:].strip()
            elif not services and line.startswith("Services:"):
                services = [name.strip() for name in line[9:].split(",") if name.strip()]
            else:
                body.append(line)
        runbooks.append(
            Runbook(id=path.stem, title=title, services=services, body="\n".join(body).strip())
        )
    return runbooks
