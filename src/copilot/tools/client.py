"""MCP client used by agents: discovery, retries and gap reporting."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Self

from mcp import Client
from mcp.server import MCPServer
from pydantic import ValidationError

from copilot.state import Evidence, Gap
from copilot.tools.base import ServerName, ToolOutput

ATTEMPTS = 3  # the first try and two retries
BACKOFF_S = (0.2, 0.6)


@dataclass(frozen=True)
class ToolResult:
    text: str
    evidence: list[Evidence] = field(default_factory=list)
    gap: Gap | None = None

    @property
    def is_error(self) -> bool:
        return self.gap is not None


class Toolbox:
    """Connects one agent to the servers it is allowed to use, and no others."""

    def __init__(
        self,
        servers: Mapping[ServerName, MCPServer],
        allowed: Sequence[ServerName],
        backoff: Sequence[float] = BACKOFF_S,
    ) -> None:
        self._servers = {name: servers[name] for name in allowed}
        self._backoff = backoff
        self._stack = AsyncExitStack()
        self._clients: dict[str, tuple[ServerName, Client]] = {}
        self._down: set[str] = set()
        self.specs: list[dict[str, Any]] = []

    async def __aenter__(self) -> Self:
        for name, server in self._servers.items():
            client = await self._stack.enter_async_context(Client(server))
            for tool in (await client.list_tools()).tools:
                self._clients[tool.name] = (name, client)
                self.specs.append(
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                        "input_schema": tool.input_schema,
                    }
                )
        return self

    async def __aexit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if isinstance(error, Exception):
            # The clients would wrap it in an ExceptionGroup, and callers could not catch it.
            kind = error = traceback = None
        await self._stack.__aexit__(kind, error, traceback)

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Call a tool. Failures come back as a `gap`, never as an exception."""
        if name not in self._clients:
            return ToolResult(text=f"There is no tool named {name!r}.")
        server, client = self._clients[name]
        if name in self._down:
            return self._failed(server, name, "still unavailable")
        reason = ""
        for attempt in range(ATTEMPTS):
            if attempt:
                await asyncio.sleep(self._backoff[min(attempt, len(self._backoff)) - 1])
            try:
                result = await client.call_tool(name, arguments)
            except Exception as exc:
                reason = type(exc).__name__
                continue
            text = "".join(getattr(block, "text", "") for block in result.content)
            if not result.is_error:
                return self._parse(text)
            if "validation error" in text:
                return ToolResult(text=text)  # wrong arguments: let the model correct them
            reason = text.removeprefix(f"Error executing tool {name}: ")
        self._down.add(name)
        return self._failed(server, name, reason)

    @staticmethod
    def _parse(text: str) -> ToolResult:
        try:
            output = ToolOutput.model_validate_json(text)
        except ValidationError:
            return ToolResult(text=text)
        shown = {
            "items": [
                {"id": i.evidence.id, "summary": i.evidence.summary, **i.data} for i in output.items
            ],
            **({"note": output.note} if output.note else {}),
        }
        compact = json.dumps(shown, ensure_ascii=False, separators=(",", ":"))
        return ToolResult(text=compact, evidence=[item.evidence for item in output.items])

    @staticmethod
    def _failed(server: ServerName, name: str, reason: str) -> ToolResult:
        gap = Gap(source=server, message=f"{name} failed after {ATTEMPTS} attempts ({reason})")
        text = f"{name} is unavailable. Continue without it and say what could not be checked."
        return ToolResult(text=text, gap=gap)
