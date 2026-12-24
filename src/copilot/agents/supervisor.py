"""Supervisor agent. Plans, picks the next agents, and writes the conclusion. Has no tools."""

from __future__ import annotations

from copilot.agents.base import Runtime, alert_context, ask_for, context_message
from copilot.state import InvestigationState, SupervisorDecision

# Steps kept back so the critic and a last conclusion always fit.
RESERVED_STEPS = 2


def must_conclude(rt: Runtime, state: InvestigationState) -> bool:
    if rt.budget.steps_left <= RESERVED_STEPS or rt.budget.nearly_spent():
        return True
    return bool(state.get("critic_feedback")) and state.get("revision_count", 0) >= (
        rt.settings.max_revisions
    )


async def run(rt: Runtime, state: InvestigationState) -> SupervisorDecision:
    final = must_conclude(rt, state)
    evidence = [{"id": e.id, "summary": e.summary} for e in state.get("evidence", [])]
    message = context_message(
        **alert_context(state["alert"], rt.services),
        reports=state.get("reports", []),
        evidence=evidence,
        gaps=state.get("errors", []),
        previous_hypotheses=state.get("hypotheses", []),
        critic_feedback=state.get("critic_feedback", []),
        agent_steps_left=max(0, rt.budget.steps_left - RESERVED_STEPS),
        must_conclude=final,
    )
    decision = await ask_for(rt, "supervisor", "supervisor", message, SupervisorDecision)
    if final or not decision.tasks:
        return decision.model_copy(update={"action": "conclude", "tasks": []})
    if decision.action == "conclude":
        return decision.model_copy(update={"tasks": []})
    # One task per agent, and never more than the steps allow.
    tasks = list({task.agent: task for task in reversed(decision.tasks)}.values())[::-1]
    return decision.model_copy(update={"tasks": tasks[: rt.budget.steps_left - RESERVED_STEPS]})
