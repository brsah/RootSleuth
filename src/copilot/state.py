"""Shared state models (SPEC.md section 5)."""

from __future__ import annotations

import operator
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Annotated, Any, Literal, TypedDict

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class FaultType(StrEnum):
    BAD_DEPLOYMENT = "bad_deployment"
    MEMORY_LEAK = "memory_leak"
    DEPENDENCY_TIMEOUT = "dependency_timeout"
    CONNECTION_POOL_EXHAUSTION = "connection_pool_exhaustion"
    MISCONFIGURATION = "misconfiguration"
    NONE = "none"


class Outcome(StrEnum):
    ROOT_CAUSE_FOUND = "root_cause_found"
    NO_FAULT_FOUND = "no_fault_found"
    INCONCLUSIVE = "inconclusive"


class Setup(StrEnum):
    """The four setups compared in SPEC.md section 8."""

    VECTOR = "vector"
    GRAPH = "graph"
    SINGLE = "single"
    MULTI = "multi"


SpecialistName = Literal["metrics", "logs", "topology", "knowledge"]
SPECIALISTS: tuple[SpecialistName, ...] = ("metrics", "logs", "topology", "knowledge")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Alert(Strict):
    title: str = Field(min_length=1, max_length=300)
    service: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=4000)
    severity: Literal["info", "warning", "critical"] = "critical"
    starts_at: AwareDatetime


class TimeWindow(Strict):
    """The incident window, preceded by a baseline of equal length."""

    baseline_start: AwareDatetime
    start: AwareDatetime
    alert_at: AwareDatetime
    end: AwareDatetime

    @classmethod
    def around(cls, alert_at: datetime, lookback_min: int, tail_min: int) -> TimeWindow:
        start = alert_at - timedelta(minutes=lookback_min)
        end = alert_at + timedelta(minutes=tail_min)
        return cls(baseline_start=start - (end - start), start=start, alert_at=alert_at, end=end)


class Evidence(Strict):
    id: str
    source: Literal["metrics", "logs", "topology", "knowledge"]
    summary: str
    reference: dict[str, Any] = Field(default_factory=dict)


class Hypothesis(Strict):
    service: str = Field(description="Component where the fault starts, from the service list")
    fault_type: FaultType
    cause: str = Field(description="One or two factual sentences, each backed by cited evidence")
    confidence: float = Field(ge=0, le=1, description="0 to 1")
    evidence_ids: list[str] = Field(description="Exact ids of the evidence that supports the cause")
    next_step: str = Field(description="One suggested action for a human to consider")


class Finding(Strict):
    statement: str = Field(description="One factual observation")
    evidence_ids: list[str]


class AgentFindings(Strict):
    """What a specialist reports to the supervisor."""

    findings: list[Finding]
    summary: str = Field(description="Two sentences at most")


class AgentReport(Strict):
    agent: SpecialistName
    question: str
    findings: list[Finding]
    summary: str


class AgentTask(Strict):
    agent: SpecialistName
    question: str = Field(description="What this agent should find out")


class SupervisorDecision(Strict):
    action: Literal["investigate", "conclude"]
    plan: str = Field(description="One or two sentences on what happens next and why")
    tasks: list[AgentTask] = Field(description="Empty when concluding")
    outcome: Outcome | None = Field(description="Null when investigating")
    hypotheses: list[Hypothesis] = Field(description="Up to 3, most likely first")


class Conclusion(Strict):
    """What the single-agent setups return."""

    outcome: Outcome
    hypotheses: list[Hypothesis] = Field(description="Up to 3, most likely first")
    summary: str


class Verdict(Strict):
    hypothesis: int = Field(description="Zero-based index of the hypothesis")
    supported: bool
    reason: str


class CriticReview(Strict):
    verdicts: list[Verdict]


class RejectedHypothesis(Strict):
    """An answer the critic turned down, kept so people can see it."""

    hypothesis: Hypothesis
    reason: str


class Gap(Strict):
    """Something that could not be checked."""

    source: str
    message: str


CapName = Literal["steps", "tokens", "cost", "time"]


class RunStats(Strict):
    step_count: int = 0
    revision_count: int = 0
    tokens_used: int = 0
    cost: float = 0.0
    duration_s: float = 0.0


class Report(Strict):
    incident_id: str
    setup: Setup
    alert: Alert
    outcome: Outcome
    summary: str
    hypotheses: list[Hypothesis]
    evidence: list[Evidence]
    rejected: list[RejectedHypothesis] = Field(default_factory=list)
    gaps: list[Gap]
    partial: bool = False
    cap_reached: CapName | None = None
    stats: RunStats
    llm: str = ""


def merge_evidence(left: list[Evidence], right: list[Evidence]) -> list[Evidence]:
    """Keep the first copy of each evidence id, in order."""
    merged = {item.id: item for item in left}
    for item in right:
        merged.setdefault(item.id, item)
    return list(merged.values())


def first_set(old: CapName | None, new: CapName | None) -> CapName | None:
    """Keep the first cap when several agents hit one at the same time."""
    return old or new


class InvestigationState(TypedDict, total=False):
    """LangGraph state. Annotated fields are merged when agents run in parallel."""

    scenario_id: str
    alert: Alert
    time_window: TimeWindow
    plan: str
    tasks: list[AgentTask]
    evidence: Annotated[list[Evidence], merge_evidence]
    reports: Annotated[list[AgentReport], operator.add]
    errors: Annotated[list[Gap], operator.add]
    hypotheses: list[Hypothesis]
    outcome: Outcome | None
    summary: str
    critic_feedback: list[str]
    rejected: Annotated[list[RejectedHypothesis], operator.add]
    step_count: int
    revision_count: int
    tokens_used: int
    cost: float
    started_at: datetime
    cap_reached: Annotated[CapName | None, first_set]
    report: Report
