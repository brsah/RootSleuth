"""Test doubles. Unit tests never use the network, a database or a real LLM."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from copilot.agents.base import Runtime
from copilot.budget import Budget
from copilot.config import Settings
from copilot.llm.base import LLMReply, ToolCall, Usage
from copilot.state import Evidence
from copilot.tools.base import ServerName, ToolItem, ToolOutput

USAGE = Usage(input_tokens=100, output_tokens=20)
Step = LLMReply | Exception | Callable[[list[dict[str, Any]]], LLMReply]


def answer(value: BaseModel, cost: float = 0.01) -> LLMReply:
    return LLMReply(
        content=[{"type": "text", "text": value.model_dump_json()}],
        parsed=value,
        usage=USAGE,
        cost=cost,
    )


def calls(*requested: tuple[str, dict[str, Any]], cost: float = 0.01) -> LLMReply:
    tool_calls = [ToolCall(f"t{i}", name, args) for i, (name, args) in enumerate(requested)]
    content = [
        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in tool_calls
    ]
    return LLMReply(content=content, tool_calls=tool_calls, usage=USAGE, cost=cost)


class FakeLLM:
    """Plays back one script per agent. Repeats the last step when a script runs out."""

    name = "fake"

    def __init__(self, scripts: dict[str, Sequence[Step]], delay: float = 0) -> None:
        self._scripts = {agent: list(steps) for agent, steps in scripts.items()}
        self._delay = delay
        self.requests: dict[str, list[dict[str, Any]]] = defaultdict(list)

    async def complete(self, *, agent: str, messages: Any, **request: Any) -> LLMReply:
        self.requests[agent].append({"messages": list(messages), **request})
        await asyncio.sleep(self._delay)
        script = self._scripts[agent]
        step = script.pop(0) if len(script) > 1 else script[0]
        if isinstance(step, Exception):
            raise step
        return step if isinstance(step, LLMReply) else step(messages)


def item(evidence_id: str, summary: str = "something", source: Any = "metrics") -> ToolItem:
    return ToolItem(evidence=Evidence(id=evidence_id, source=source, summary=summary))


class FakeServers:
    """MCP servers with one simple tool each. Names in `broken` always fail."""

    def __init__(self, broken: Sequence[str] = (), log_text: str = "payment: refused") -> None:
        self.calls: dict[str, int] = defaultdict(int)
        self._broken = set(broken)
        self._log_text = log_text

    def _use(self, server: str) -> None:
        self.calls[server] += 1
        if server in self._broken:
            raise ToolError("UNAVAILABLE: ServiceUnavailable")

    def build(self) -> dict[ServerName, MCPServer]:
        names: tuple[ServerName, ...] = ("metrics", "logs", "topology", "knowledge", "evidence")
        servers = {name: MCPServer(name, log_level="CRITICAL") for name in names}

        @servers["metrics"].tool()
        def get_metric(service: str) -> ToolOutput:
            """Metrics."""
            self._use("metrics")
            return ToolOutput(items=[item("metric/payment/error_rate/30", "payment error_rate")])

        @servers["logs"].tool()
        def search_logs(query: str) -> ToolOutput:
            """Logs."""
            self._use("logs")
            return ToolOutput(items=[item("log/1", self._log_text, "logs")])

        @servers["topology"].tool()
        def get_recent_changes(service: str) -> ToolOutput:
            """Changes."""
            self._use("topology")
            return ToolOutput(items=[item("change/c1", "Deployment to payment", "topology")])

        @servers["knowledge"].tool()
        def search_runbooks(query: str) -> ToolOutput:
            """Runbooks."""
            self._use("knowledge")
            return ToolOutput(items=[item("runbook/1", "Runbook", "knowledge")])

        @servers["evidence"].tool()
        def get_evidence(id: str) -> ToolOutput:
            """Evidence."""
            self._use("evidence")
            return ToolOutput(items=[item(id)])

        return servers


FIRST_CALL: dict[str, tuple[str, dict[str, Any]]] = {
    "metrics": ("get_metric", {"service": "all"}),
    "logs": ("search_logs", {"query": ""}),
    "topology": ("get_recent_changes", {"service": "all"}),
    "knowledge": ("search_runbooks", {"query": "errors"}),
}


def make_runtime(
    llm: Any,
    servers: FakeServers | None = None,
    *,
    budget: dict[str, Any] | None = None,
    **env: Any,
) -> tuple[Runtime, list[tuple[str, dict[str, Any]]]]:
    settings = Settings(llm_provider="offline", embedding_provider="hash", **env)
    limits = Budget.from_settings(settings)
    for name, value in (budget or {}).items():
        setattr(limits, name, value)
    events: list[tuple[str, dict[str, Any]]] = []
    runtime = Runtime(
        incident_id="inc-test",
        settings=settings,
        llm=llm,
        budget=limits,
        servers=(servers or FakeServers()).build(),
        services=["frontend", "checkout", "payment"],
        emit=lambda event, data: events.append((event, data)),
    )
    return runtime, events
