"""Turn the final state into a report. Plain code, so the rules always hold."""

from __future__ import annotations

from copilot.agents.base import Runtime
from copilot.state import (
    FaultType,
    Gap,
    Hypothesis,
    InvestigationState,
    Outcome,
    RejectedHypothesis,
    Report,
    RunStats,
    Setup,
)

MAX_HYPOTHESES = 3
# Without metrics, "normal behaviour" can't be claimed.
NEEDED_FOR_NO_FAULT = {"metrics"}


def decide_outcome(
    state: InvestigationState, hypotheses: list[Hypothesis], threshold: float
) -> Outcome:
    if any(h.confidence >= threshold for h in hypotheses):
        return Outcome.ROOT_CAUSE_FOUND
    failed = {gap.source for gap in state.get("errors", [])}
    looked_at = {item.source for item in state.get("evidence", [])}
    if (
        state.get("outcome") == Outcome.NO_FAULT_FOUND
        and not hypotheses
        and looked_at >= NEEDED_FOR_NO_FAULT
        and not failed
        and not state.get("cap_reached")
    ):
        return Outcome.NO_FAULT_FOUND
    return Outcome.INCONCLUSIVE


def summarize(outcome: Outcome, hypotheses: list[Hypothesis], services_checked: int) -> str:
    if outcome == Outcome.ROOT_CAUSE_FOUND:
        top = hypotheses[0]
        fault = top.fault_type.value.replace("_", " ")
        return f"Most likely cause: {fault} in {top.service} ({top.confidence:.0%} confidence)."
    if outcome == Outcome.NO_FAULT_FOUND:
        return f"No fault found. {services_checked} pieces of evidence show normal behaviour."
    return "Inconclusive. The evidence is missing, weak or contradictory."


def still_rejected(
    rejected: list[RejectedHypothesis], accepted: list[Hypothesis]
) -> list[RejectedHypothesis]:
    """One entry per answer with its latest reason, without answers accepted after a revision."""
    final = {(h.service, h.fault_type) for h in accepted}
    latest = {(r.hypothesis.service, r.hypothesis.fault_type): r for r in rejected}
    return [item for key, item in latest.items() if key not in final]


def build_report(rt: Runtime, setup: Setup, state: InvestigationState) -> Report:
    hypotheses = sorted(
        (h for h in state.get("hypotheses", []) if h.evidence_ids),
        key=lambda h: -h.confidence,
    )
    hypotheses = [h for h in hypotheses if h.fault_type != FaultType.NONE][:MAX_HYPOTHESES]
    evidence = state.get("evidence", [])
    outcome = decide_outcome(state, hypotheses, rt.settings.confidence_threshold)
    rejected = still_rejected(state.get("rejected", []), hypotheses)
    cited = {i for h in [*hypotheses, *(r.hypothesis for r in rejected)] for i in h.evidence_ids}
    gaps = list({(g.source, g.message): g for g in state.get("errors", [])}.values())
    cap = state.get("cap_reached")
    if cap:
        gaps.append(Gap(source="caps", message=f"Stopped early: the {cap} cap was reached"))
    shown = [e for e in evidence if e.id in cited] if cited else evidence[:10]
    return Report(
        incident_id=rt.incident_id,
        setup=setup,
        alert=state["alert"],
        outcome=outcome,
        summary=summarize(outcome, hypotheses, len(evidence)),
        hypotheses=hypotheses,
        evidence=shown,
        rejected=rejected,
        gaps=gaps,
        partial=bool(gaps),
        cap_reached=cap,
        stats=RunStats(
            step_count=rt.budget.steps,
            revision_count=state.get("revision_count", 0),
            tokens_used=rt.budget.tokens,
            cost=round(rt.budget.cost, 6),
            duration_s=round(rt.budget.elapsed, 2),
        ),
        llm=rt.llm.name,
    )
