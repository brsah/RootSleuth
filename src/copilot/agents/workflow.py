"""LangGraph workflows: the multi-agent team and the single-agent baseline."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from types import ModuleType
from typing import Any, cast

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from copilot.agents import critic, knowledge, logs, metrics, single, supervisor, topology
from copilot.agents.base import Runtime
from copilot.agents.critic import check_citations
from copilot.agents.report import build_report
from copilot.budget import CapReached
from copilot.llm import LLMError
from copilot.obs import log_step
from copilot.state import (
    SPECIALISTS,
    AgentTask,
    Alert,
    Gap,
    InvestigationState,
    Report,
    Setup,
    SpecialistName,
    TimeWindow,
)

Update = dict[str, Any]
Node = Callable[[Any], Awaitable[Update]]
AGENTS: dict[SpecialistName, ModuleType] = {
    "metrics": metrics,
    "logs": logs,
    "topology": topology,
    "knowledge": knowledge,
}
RECURSION_LIMIT = 60


def _step(rt: Runtime, agent: str, work: Node) -> Node:
    """Count, time, trace and log one agent step. Turns a cap into a normal state update."""

    async def node(state: Any) -> Update:
        began, tokens_before = time.monotonic(), rt.budget.tokens
        update: Update = {}
        try:
            rt.budget.start_step()
            rt.emit("agent_started", {"agent": agent, "step": rt.budget.steps})
            with rt.tracer.span(agent, as_type="agent"):
                update = await work(state)
        except CapReached as exc:
            update = {"cap_reached": exc.cap}
        except LLMError as exc:
            update = {"errors": [Gap(source=agent, message=str(exc))]}
            if agent == "supervisor":
                update["tasks"] = []
        log_step(
            "agent_step",
            incident_id=rt.incident_id,
            agent=agent,
            latency_s=round(time.monotonic() - began, 3),
            tokens=rt.budget.tokens - tokens_before,
            step=rt.budget.steps,
        )
        rt.emit("agent_finished", {"agent": agent, "step": rt.budget.steps})
        return update

    return node


def _counters(rt: Runtime) -> Update:
    return {
        "step_count": rt.budget.steps,
        "tokens_used": rt.budget.tokens,
        "cost": rt.budget.cost,
    }


def _supervisor(rt: Runtime) -> Node:
    async def work(state: InvestigationState) -> Update:
        decision = await supervisor.run(rt, state)
        rt.emit("plan", {"action": decision.action, "plan": decision.plan})
        update: Update = {**_counters(rt), "plan": decision.plan, "tasks": decision.tasks}
        if decision.action == "conclude":
            update |= {"hypotheses": decision.hypotheses[:3], "outcome": decision.outcome}
        return update

    return _step(rt, "supervisor", work)


def _specialist(rt: Runtime, name: SpecialistName) -> Node:
    async def work(payload: dict[str, Any]) -> Update:
        task: AgentTask = payload["task"]
        report, run = await AGENTS[name].run(rt, payload["alert"], task.question)
        rt.emit("findings", {"agent": name, "summary": report.summary})
        update: Update = {"reports": [report], "evidence": run.evidence, "errors": run.gaps}
        return update

    return _step(rt, name, work)


def _critic(rt: Runtime) -> Node:
    async def work(state: InvestigationState) -> Update:
        result = await critic.run(
            rt, state["alert"], state.get("hypotheses", []), state.get("evidence", [])
        )
        revisions = state.get("revision_count", 0)
        can_revise = revisions < rt.settings.max_revisions and rt.budget.steps_left >= 2
        rt.emit("review", {"supported": len(result.supported), "feedback": result.feedback})
        update: Update = {
            **_counters(rt),
            "errors": result.run.gaps,
            "rejected": result.rejected,
        }
        if result.run.cap:
            # The review did not finish, so keep only what the citation check allows.
            return update | {
                "cap_reached": result.run.cap,
                "hypotheses": result.supported,
                "critic_feedback": [],
            }
        if result.feedback and not result.supported and can_revise:
            # Nothing survived: ask the supervisor for another answer.
            return update | {
                "critic_feedback": result.feedback,
                "revision_count": revisions + 1,
            }
        return update | {"hypotheses": result.supported, "critic_feedback": []}

    return _step(rt, "critic", work)


def _route_supervisor(state: InvestigationState) -> list[Send] | str:
    if state.get("cap_reached"):
        return "report"
    if tasks := state.get("tasks"):
        return [Send(task.agent, {"task": task, "alert": state["alert"]}) for task in tasks]
    return "critic" if state.get("hypotheses") else "report"


def _route_critic(state: InvestigationState) -> str:
    if state.get("cap_reached") or not state.get("critic_feedback"):
        return "report"
    return "supervisor"


def _report(rt: Runtime, setup: Setup) -> Node:
    async def node(state: InvestigationState) -> Update:
        kept, problems = check_citations(state.get("hypotheses", []), state.get("evidence", []))
        gaps = [Gap(source="citations", message=problem) for problem in problems]
        final = cast(
            InvestigationState,
            {**state, "hypotheses": kept, "errors": [*state.get("errors", []), *gaps]},
        )
        return {**_counters(rt), "report": build_report(rt, setup, final)}

    return node


def _single(rt: Runtime, setup: Setup) -> Node:
    async def node(state: InvestigationState) -> Update:
        run = await single.run(rt, state["alert"], single.SERVERS[setup])
        update: Update = {
            "evidence": run.evidence,
            "errors": run.gaps,
            "cap_reached": run.cap,
        }
        if run.answer:
            update |= {"hypotheses": run.answer.hypotheses[:3], "outcome": run.answer.outcome}
        return update

    return _step(rt, "single", node)


def build_workflow(rt: Runtime, setup: Setup) -> Any:
    graph: Any = StateGraph(InvestigationState)
    graph.add_node("report", _report(rt, setup))
    graph.add_edge("report", END)
    if setup is not Setup.MULTI:
        graph.add_node("single", _single(rt, setup))
        graph.add_edge(START, "single")
        graph.add_edge("single", "report")
        return graph.compile()
    graph.add_node("supervisor", _supervisor(rt))
    graph.add_node("critic", _critic(rt))
    graph.add_edge(START, "supervisor")
    for name in SPECIALISTS:
        graph.add_node(name, _specialist(rt, name))
        graph.add_edge(name, "supervisor")
    targets = [*SPECIALISTS, "critic", "report"]
    graph.add_conditional_edges("supervisor", _route_supervisor, targets)
    graph.add_conditional_edges("critic", _route_critic, ["supervisor", "report"])
    return graph.compile()


async def investigate(rt: Runtime, setup: Setup, alert: Alert, window: TimeWindow) -> Report:
    """Run one incident from alert to report."""
    rt.emit("started", {"setup": setup.value, "alert": alert.title})
    initial: InvestigationState = {
        "scenario_id": rt.incident_id,
        "alert": alert,
        "time_window": window,
        "evidence": [],
        "reports": [],
        "errors": [],
        "hypotheses": [],
        "critic_feedback": [],
        "rejected": [],
        "revision_count": 0,
        "started_at": datetime.now(UTC),
    }
    with rt.tracer.span("investigation", as_type="chain", metadata={"setup": setup.value}):
        final = await build_workflow(rt, setup).ainvoke(
            initial, {"recursion_limit": RECURSION_LIMIT}
        )
    report: Report = final["report"]
    return report
