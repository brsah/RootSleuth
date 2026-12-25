"""Critic agent. Rejects hypotheses that their cited evidence does not support."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from copilot.agents.base import Runtime, ToolRun, alert_context, context_message, run_with_tools
from copilot.state import Alert, CriticReview, Evidence, Hypothesis, RejectedHypothesis


def check_citations(
    hypotheses: Sequence[Hypothesis], evidence: Sequence[Evidence]
) -> tuple[list[Hypothesis], list[str]]:
    """Drop unknown evidence ids, then reject any hypothesis left without one."""
    known = {item.id for item in evidence}
    kept, problems = [], []
    for hypothesis in hypotheses:
        ids = list(dict.fromkeys(i for i in hypothesis.evidence_ids if i in known))
        if ids:
            kept.append(hypothesis.model_copy(update={"evidence_ids": ids}))
        else:
            problems.append(f"{hypothesis.service}/{hypothesis.fault_type}: cites no real evidence")
    return kept, problems


@dataclass(frozen=True)
class CriticResult:
    supported: list[Hypothesis]
    feedback: list[str]
    run: ToolRun[CriticReview]
    rejected: list[RejectedHypothesis] = field(default_factory=list)


async def run(
    rt: Runtime, alert: Alert, hypotheses: Sequence[Hypothesis], evidence: Sequence[Evidence]
) -> CriticResult:
    kept, feedback = check_citations(hypotheses, evidence)
    if not kept:
        return CriticResult([], feedback, ToolRun())
    cited = {i for hypothesis in kept for i in hypothesis.evidence_ids}
    message = context_message(
        **alert_context(alert, rt.services),
        hypotheses=[{"index": i, **h.model_dump(mode="json")} for i, h in enumerate(kept)],
        cited_evidence=[{"id": e.id, "summary": e.summary} for e in evidence if e.id in cited],
    )
    run_ = await run_with_tools(
        rt, "critic", "critic", message, CriticReview, ["evidence"], max_turns=3
    )
    if run_.answer is None:
        return CriticResult(kept, feedback, run_)  # the caller reports the gap
    verdicts = {v.hypothesis: v for v in run_.answer.verdicts}
    supported, rejected = [], []
    for index, hypothesis in enumerate(kept):
        verdict = verdicts.get(index)
        if verdict and verdict.supported:
            supported.append(hypothesis)
        else:
            reason = verdict.reason if verdict else "the critic gave no verdict"
            feedback.append(f"{hypothesis.service}/{hypothesis.fault_type}: {reason}")
            rejected.append(RejectedHypothesis(hypothesis=hypothesis, reason=reason))
    return CriticResult(supported, feedback, run_, rejected)
