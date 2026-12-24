"""Qwen and other open models: Ollama, or any service with an OpenAI-compatible API."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from copilot.config import ConfigError, Settings
from copilot.llm import http
from copilot.llm.base import LLMError, LLMReply, ToolCall, Usage
from copilot.llm.pricing import Price, price_for
from copilot.prompts import load_answer_format

FREE = Price(0, 0, 0, 0)
THINKING = re.compile(r"<think>.*?</think>", re.S)


class OpenAICompatibleLLM:
    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_s: float = 1.0,
    ) -> None:
        self.name = model or settings.llm_model
        self._settings = settings
        self._transport = transport
        self._backoff_s = backoff_s
        self._headers: dict[str, str] = {}
        if settings.llm_provider == "ollama":
            self._url = f"{settings.ollama_url.rstrip('/')}/v1/chat/completions"
            self._price = FREE
            return
        if not settings.llm_base_url:
            raise ConfigError("LLM_PROVIDER=openai_compatible needs LLM_BASE_URL")
        self._url = f"{settings.llm_base_url.rstrip('/')}/chat/completions"
        self._price = price_for(settings, self.name)
        if key := settings.llm_api_key.get_secret_value():
            self._headers["Authorization"] = f"Bearer {key}"

    async def complete(
        self,
        *,
        agent: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: type[BaseModel],
        tools: list[dict[str, Any]] | None = None,
        allow_tools: bool = True,
    ) -> LLMReply:
        json_schema = schema.model_json_schema()
        answer_format = f"{load_answer_format(self._settings)}\n{json.dumps(json_schema)}"
        request: dict[str, Any] = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": f"{system}\n\n{answer_format}"},
                *_to_openai(messages),
            ],
            "max_tokens": self._settings.llm_max_output_tokens,
        }
        if not self._settings.llm_thinking:
            request["reasoning_effort"] = "none"
        usage = Usage()
        if tools and allow_tools:
            # A forced answer format would stop the model from calling tools, so leave it out here.
            message, usage = await self._send({**request, "tools": _tools(tools)})
            if calls := _tool_calls(message):
                return self._reply(message, usage, calls=calls)
            if parsed := _parse(message, schema):
                return self._reply(message, usage, parsed=parsed)
        # Ollama ignores `tool_choice`, so tools are left out when the model has to answer.
        request["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "strict": True, "schema": json_schema},
        }
        message, more = await self._send(request)
        usage = Usage(
            usage.input_tokens + more.input_tokens, usage.output_tokens + more.output_tokens
        )
        return self._reply(message, usage, parsed=_parse(message, schema))

    def _reply(
        self,
        message: dict[str, Any],
        usage: Usage,
        calls: list[ToolCall] | None = None,
        parsed: BaseModel | None = None,
    ) -> LLMReply:
        # `_to_openai` sends this back unchanged on the next turn. Thinking text is left out.
        content: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
        if calls:
            content["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in calls
            ]
        cost = self._price.cost(usage)
        return LLMReply(
            content=content, tool_calls=calls or [], parsed=parsed, usage=usage, cost=cost
        )

    async def _send(self, request: dict[str, Any]) -> tuple[dict[str, Any], Usage]:
        ollama = self._settings.llm_provider == "ollama"
        body = await http.post(
            self._url,
            request,
            headers=self._headers,
            timeout_s=self._settings.llm_timeout_s,
            retries=self._settings.llm_max_retries,
            backoff_s=self._backoff_s,
            transport=self._transport,
            not_found=f"Ollama does not have {self.name}, run `make model`" if ollama else "",
        )
        return _read(body)


def _to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the conversation from the Anthropic format that the agents use."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            converted.append(content)
        elif isinstance(content, str):
            converted.append({"role": "user", "content": content})
        else:
            converted += [
                {"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]}
                for b in content
            ]
    return converted


def _tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in tools
    ]


def _tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    calls = []
    for number, raw in enumerate(message.get("tool_calls") or []):
        function = raw["function"]
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:
            arguments = {}
        # Without usable arguments the tool answers with an error that the model can correct.
        if not isinstance(arguments, dict):
            arguments = {}
        calls.append(ToolCall(raw.get("id") or f"call_{number}", function["name"], arguments))
    return calls


def _parse(message: dict[str, Any], schema: type[BaseModel]) -> BaseModel | None:
    """Read the answer, also when the model wrapped it in thinking text or a code block."""
    text = THINKING.sub("", message.get("content") or "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return schema.model_validate_json(text[start : end + 1])
    except ValidationError:
        return None


def _read(body: dict[str, Any]) -> tuple[dict[str, Any], Usage]:
    try:
        message: dict[str, Any] = body["choices"][0]["message"]
        usage = body.get("usage") or {}
        return message, Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("the LLM sent a reply that could not be read") from exc
