"""Two simple rules that use no LLM. A real system has to beat them."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from copilot.scenarios.format import Change
from copilot.state import Alert, FaultType, Hypothesis
from evals.truth import Truth

RULES = ("rule-alerting-service", "rule-latest-change")


def most_common_fault(dev: Iterable[Truth]) -> FaultType:
    """The most common fault type in dev. Ties go to the first name in alphabetical order."""
    counts = Counter(t.fault_type for t in dev if t.fault_type != FaultType.NONE)
    if not counts:
        return FaultType.BAD_DEPLOYMENT
    return min(counts, key=lambda fault: (-counts[fault], fault.value))


def _latest(changes: Iterable[Change], alert: Alert, service: str | None = None) -> Change | None:
    before = [c for c in changes if c.at <= alert.starts_at and service in (None, c.service)]
    return max(before, key=lambda change: change.at, default=None)


def _fault(change: Change | None, default: FaultType) -> FaultType:
    if change is None:
        return default
    return FaultType.BAD_DEPLOYMENT if change.kind == "deployment" else FaultType.MISCONFIGURATION


def blame(rule: str, alert: Alert, changes: list[Change], default: FaultType) -> Hypothesis:
    if rule == "rule-alerting-service":
        service, change = alert.service, _latest(changes, alert, alert.service)
    else:
        change = _latest(changes, alert)
        service = change.service if change else alert.service
    return Hypothesis(
        service=service,
        fault_type=_fault(change, default),
        cause=f"Chosen by {rule}.",
        confidence=1.0,
        evidence_ids=[],
        next_step="",
    )
