"""Shared behaviour of the four specialist agents."""

from __future__ import annotations

from copilot.agents.base import Runtime, ToolRun, alert_context, context_message, run_with_tools
from copilot.state import AgentFindings, AgentReport, Alert, Finding, SpecialistName
from copilot.tools.base import ServerName


async def investigate(
    rt: Runtime, agent: SpecialistName, server: ServerName, alert: Alert, question: str
) -> tuple[AgentReport, ToolRun[AgentFindings]]:
    """Answer one question from the supervisor, using a single MCP server."""
    message = context_message(**alert_context(alert, rt.services), question=question)
    run = await run_with_tools(rt, agent, agent, message, AgentFindings, [server])
    known = {item.id for item in run.evidence}
    if run.answer is None:
        # Pass on what the tools returned, so an interrupted agent is still useful.
        findings = [Finding(statement=e.summary, evidence_ids=[e.id]) for e in run.evidence[:5]]
        summary = "Stopped before finishing; these are raw tool results."
    else:
        summary = run.answer.summary
        findings = [
            Finding(statement=f.statement, evidence_ids=[i for i in f.evidence_ids if i in known])
            for f in run.answer.findings
        ]
    report = AgentReport(agent=agent, question=question, findings=findings, summary=summary)
    return report, run
