"""Thin MCP wrappers around the tool functions.

The application runs these servers in memory, one set per incident. For debugging, one can also
run over stdio: `python -m copilot.tools.server logs --scenario syn-001`.
"""

from __future__ import annotations

import argparse
import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any, get_args

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from copilot.tools.base import ServerName, ToolContext, ToolInputError, ToolOutput
from copilot.tools.evidence import get_evidence
from copilot.tools.knowledge import find_similar_incidents, search_runbooks
from copilot.tools.logs import search_logs
from copilot.tools.metrics import get_metric
from copilot.tools.topology import (
    get_blast_radius,
    get_dependencies,
    get_recent_changes,
    get_trace_problems,
)

UNAVAILABLE = "UNAVAILABLE"

TOOLS: dict[ServerName, tuple[Callable[..., ToolOutput], ...]] = {
    "metrics": (get_metric,),
    "logs": (search_logs,),
    "topology": (get_dependencies, get_blast_radius, get_recent_changes, get_trace_problems),
    "knowledge": (search_runbooks, find_similar_incidents),
    "evidence": (get_evidence,),
}


def _bind(ctx: ToolContext, tool: Callable[..., ToolOutput]) -> Callable[..., ToolOutput]:
    """Fix `ctx`, and hide it from the signature that becomes the tool's schema."""

    @wraps(tool)
    def bound(**arguments: Any) -> ToolOutput:
        try:
            return tool(ctx, **arguments)
        except ToolInputError as exc:
            return ToolOutput(note=str(exc))
        except Exception as exc:
            # Say what kind of failure it was, but keep connection details out of the prompt.
            raise ToolError(f"{UNAVAILABLE}: {type(exc).__name__}") from None

    signature = inspect.signature(tool, eval_str=True)
    parameters = [p for name, p in signature.parameters.items() if name != "ctx"]
    bound.__signature__ = signature.replace(parameters=parameters)  # type: ignore[attr-defined]
    bound.__annotations__ = {p.name: p.annotation for p in parameters} | {"return": ToolOutput}
    return bound


def build_server(name: ServerName, ctx: ToolContext) -> MCPServer:
    server = MCPServer(f"copilot-{name}", log_level="CRITICAL")
    for tool in TOOLS[name]:
        server.add_tool(_bind(ctx, tool), description=inspect.getdoc(tool))
    return server


def main() -> None:
    from copilot.config import Settings, load_dotenv
    from copilot.services import Services

    parser = argparse.ArgumentParser(description="Run one MCP server over stdio")
    parser.add_argument("server", choices=get_args(ServerName))
    parser.add_argument("--scenario", required=True, help="scenario to read, already seeded")
    args = parser.parse_args()
    load_dotenv()
    services = Services(Settings.from_env())
    build_server(args.server, services.scenario_context(args.scenario)).run("stdio")


if __name__ == "__main__":
    main()
