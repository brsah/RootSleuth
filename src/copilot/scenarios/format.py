"""File formats for scenarios and seed data (SPEC.md section 4)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from copilot.state import Alert


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LogLine(Record):
    ts: AwareDatetime
    service: str
    level: str
    body: str
    trace_id: str | None = None


class SpanRecord(Record):
    trace_id: str
    span_id: str
    parent_id: str | None = None
    service: str
    operation: str
    start: AwareDatetime
    duration_ms: float
    error: bool = False
    message: str = ""


class Change(Record):
    id: str
    kind: Literal["deployment", "config"]
    service: str
    at: AwareDatetime
    version: str = ""
    description: str = ""


@dataclass(frozen=True)
class MetricPoint:
    ts: datetime
    service: str
    metric: str
    value: float


@dataclass(frozen=True)
class Scenario:
    """Everything an investigation may see."""

    id: str
    alert: Alert
    logs: list[LogLine]
    changes: list[Change]


class TopologyService(Record):
    name: str
    team: str
    description: str = ""
    depends_on: list[str] = Field(default_factory=list)


class TopologyDatabase(Record):
    name: str
    description: str = ""


class Topology(Record):
    system: str
    services: list[TopologyService]
    databases: list[TopologyDatabase]

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.services] + [d.name for d in self.databases]


class Runbook(Record):
    id: str
    title: str
    services: list[str]
    body: str


class PastIncident(Record):
    id: str
    title: str
    at: AwareDatetime
    service: str
    fault_type: str
    affected: list[str]
    summary: str

    @property
    def text(self) -> str:
        return (
            f"{self.title}. Root cause: {self.service}, {self.fault_type}. "
            f"Affected: {', '.join(self.affected)}. {self.summary}"
        )
