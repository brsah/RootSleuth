"""Topology agent. Finds dependencies, blast radius, recent changes and failing calls."""

from __future__ import annotations

from copilot.agents.base import Runtime, ToolRun
from copilot.agents.specialist import investigate
from copilot.state import AgentFindings, AgentReport, Alert


async def run(
    rt: Runtime, alert: Alert, question: str
) -> tuple[AgentReport, ToolRun[AgentFindings]]:
    return await investigate(rt, "topology", "topology", alert, question)
