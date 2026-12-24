"""What every agent needs: LLM calls inside the caps, and a tool loop."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from mcp.server import MCPServer
from pydantic import BaseModel

from copilot.budget import Budget, CapReached
from copilot.config import Settings
from copilot.llm import LLM, LLMError, LLMReply
from copilot.obs import Tracer, log_step
from copilot.prompts import load_prompt
from copilot.state import Alert, CapName, Evidence, Gap
from copilot.tools.base import ServerName
from copilot.tools.client import Toolbox, ToolResult

Emit = Callable[[str, dict[str, Any]], None]


@dataclass
class Runtime:
    """Everything one incident's agents share."""

    incident_id: str
    settings: Settings
    llm: LLM
    budget: Budget
    servers: Mapping[ServerName, MCPServer]
    services: Sequence[str]
    tracer: Tracer = field(default_factory=Tracer)
    emit: Emit = lambda event, data: None


@dataclass
class ToolRun[Result: BaseModel]:
    """What an agent produced, even if it had to stop early."""

    answer: Result | None = None
    evidence: list[Evidence] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    cap: CapName | None = None


def context_message(**sections: Any) -> dict[str, Any]:
    """Give the model its input as JSON, so data can't be mistaken for instructions."""

    def plain(value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, list | tuple):
            return [plain(item) for item in value]
        return value

    body = {name: plain(value) for name, value in sections.items()}
    return {"role": "user", "content": json.dumps(body, ensure_ascii=False, indent=1)}


def alert_context(alert: Alert, services: Sequence[str]) -> dict[str, Any]:
    return {"alert": alert, "services": list(services)}


async def ask(
    rt: Runtime,
    agent: str,
    system: str,
    messages: list[dict[str, Any]],
    schema: type[BaseModel],
    tools: list[dict[str, Any]] | None = None,
    allow_tools: bool = True,
) -> LLMReply:
    """Make one LLM call. Raises `CapReached` or `LLMError`."""
    rt.budget.check()
    began = time.monotonic()
    with rt.tracer.span(f"{agent}.llm", as_type="generation", model=rt.llm.name) as span:
        try:
            async with asyncio.timeout(rt.budget.seconds_left):
                reply = await rt.llm.complete(
                    agent=agent,
                    system=system,
                    messages=messages,
                    schema=schema,
                    tools=tools,
                    allow_tools=allow_tools,
                )
        except TimeoutError:
            raise CapReached("time") from None
        usage = reply.usage
        rt.budget.add(usage.total, reply.cost)
        span.update(
            usage_details={
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "cache_read_input_tokens": usage.cache_read_tokens,
                "cache_creation_input_tokens": usage.cache_write_tokens,
            },
            cost_details={"total": reply.cost},
        )
    log_step(
        "llm_call",
        incident_id=rt.incident_id,
        agent=agent,
        latency_s=round(time.monotonic() - began, 3),
        tokens=usage.total,
        cost=round(reply.cost, 6),
        tool_calls=len(reply.tool_calls),
    )
    return reply


async def ask_for[Answer: BaseModel](
    rt: Runtime, agent: str, prompt: str, message: dict[str, Any], schema: type[Answer]
) -> Answer:
    """Ask for one structured answer without tools."""
    reply = await ask(rt, agent, load_prompt(rt.settings, prompt), [message], schema)
    if not isinstance(reply.parsed, schema):
        raise LLMError(f"{agent} returned no usable answer")
    return reply.parsed


async def run_with_tools[Answer: BaseModel](
    rt: Runtime,
    agent: str,
    prompt: str,
    message: dict[str, Any],
    schema: type[Answer],
    allowed: Sequence[ServerName],
    max_turns: int = 5,
) -> ToolRun[Answer]:
    """Let the model call its tools until it answers, a cap is hit or the LLM fails."""
    run: ToolRun[Answer] = ToolRun()
    system = load_prompt(rt.settings, prompt)
    messages = [message]
    try:
        async with Toolbox(rt.servers, allowed) as toolbox:
            for turn in range(1, max_turns + 1):
                last = turn == max_turns or rt.budget.nearly_spent(0.85)
                reply = await ask(
                    rt, agent, system, messages, schema, tools=toolbox.specs, allow_tools=not last
                )
                if not reply.tool_calls:
                    if isinstance(reply.parsed, schema):
                        run.answer = reply.parsed
                    else:
                        run.gaps.append(Gap(source=agent, message="returned no usable answer"))
                    return run
                messages.append({"role": "assistant", "content": reply.content})
                results = await _call_tools(rt, agent, toolbox, reply)
                for result in results:
                    run.evidence.extend(result.evidence)
                    if result.gap:
                        run.gaps.append(result.gap)
                        rt.emit("gap", result.gap.model_dump())
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": call.id,
                                "content": result.text,
                                "is_error": result.is_error,
                            }
                            for call, result in zip(reply.tool_calls, results, strict=True)
                        ],
                    }
                )
            run.gaps.append(Gap(source=agent, message="ran out of turns before answering"))
    except CapReached as exc:
        run.cap = exc.cap
    except LLMError as exc:
        run.gaps.append(Gap(source=agent, message=str(exc)))
        rt.emit("gap", run.gaps[-1].model_dump())
    return run


async def _call_tools(
    rt: Runtime, agent: str, toolbox: Toolbox, reply: LLMReply
) -> list[ToolResult]:
    """Run the requested calls at the same time, inside the time cap."""

    async def one(name: str, arguments: dict[str, Any]) -> ToolResult:
        began = time.monotonic()
        rt.emit("tool_call", {"agent": agent, "tool": name, "arguments": arguments})
        with rt.tracer.span(name, as_type="tool", input=arguments) as span:
            result = await toolbox.call(name, arguments)
            span.update(output=result.text[:2000])
        log_step(
            "tool_call",
            incident_id=rt.incident_id,
            agent=agent,
            tool=name,
            latency_s=round(time.monotonic() - began, 3),
            tokens=0,
            ok=not result.is_error,
        )
        return result

    try:
        async with asyncio.timeout(rt.budget.seconds_left):
            return await asyncio.gather(*(one(c.name, c.arguments) for c in reply.tool_calls))
    except TimeoutError:
        raise CapReached("time") from None
