"""Single-agent baseline. One agent with several tool servers and no critic."""

from __future__ import annotations

from collections.abc import Sequence

from copilot.agents.base import Runtime, ToolRun, alert_context, context_message, run_with_tools
from copilot.state import Alert, Conclusion, Setup
from copilot.tools.base import ServerName

SERVERS: dict[Setup, tuple[ServerName, ...]] = {
    Setup.VECTOR: ("metrics", "logs", "knowledge"),
    Setup.GRAPH: ("metrics", "topology"),
    Setup.SINGLE: ("metrics", "logs", "topology", "knowledge"),
}


async def run(rt: Runtime, alert: Alert, servers: Sequence[ServerName]) -> ToolRun[Conclusion]:
    message = context_message(**alert_context(alert, rt.services))
    return await run_with_tools(
        rt, "single", "single", message, Conclusion, servers, max_turns=rt.settings.max_steps
    )
