"""OpenAI models through the Responses API.

The older Chat Completions API does not let current models call tools while they reason.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from copilot.config import ConfigError, Settings
from copilot.llm import http
from copilot.llm.base import LLMError, LLMReply, ToolCall, Usage
from copilot.llm.pricing import price_for


def auth(settings: Settings) -> dict[str, str]:
    key = settings.openai_api_key.get_secret_value()
    if not key:
        raise ConfigError("Set OPENAI_API_KEY to use OpenAI")
    return {"Authorization": f"Bearer {key}"}


class OpenAILLM:
    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_s: float = 1.0,
    ) -> None:
        self.name = model or settings.llm_model
        self._settings = settings
        self._headers = auth(settings)
        self._price = price_for(settings, self.name)
        self._transport = transport
        self._backoff_s = backoff_s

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
        request: dict[str, Any] = {
            "model": self.name,
            "instructions": system,
            "input": _to_input(messages),
            "max_output_tokens": self._settings.llm_max_output_tokens,
            "reasoning": {"effort": self._settings.llm_effort},
            "store": False,  # OpenAI keeps no copy of the conversation for later use
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema.__name__,
                    "strict": True,
                    "schema": schema.model_json_schema(),
                }
            },
        }
        if tools:
            request["tools"] = [
                {
                    "type": "function",
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                    "strict": False,  # strict mode has no optional arguments
                }
                for tool in tools
            ]
            request["tool_choice"] = "auto" if allow_tools else "none"
        body = await http.post(
            f"{self._settings.openai_url}/responses",
            request,
            headers=self._headers,
            timeout_s=self._settings.llm_timeout_s,
            retries=self._settings.llm_max_retries,
            backoff_s=self._backoff_s,
            transport=self._transport,
            not_found=f"OpenAI has no model {self.name} for this key",
        )
        try:
            return self._to_reply(body, schema)
        except (KeyError, TypeError, AttributeError) as exc:
            raise LLMError("the LLM sent a reply that could not be read") from exc

    def _to_reply(self, body: dict[str, Any], schema: type[BaseModel]) -> LLMReply:
        output: list[dict[str, Any]] = body["output"]
        raw = body["usage"]
        details = raw.get("input_tokens_details") or {}
        cached = details.get("cached_tokens") or 0
        written = details.get("cache_write_tokens") or 0
        usage = Usage(
            input_tokens=raw["input_tokens"] - cached - written,
            output_tokens=raw["output_tokens"],
            cache_read_tokens=cached,
            cache_write_tokens=written,
        )
        cost = self._price.cost(usage)
        if body.get("status") != "completed":
            # Cut off, for example at the token limit. It still costs money.
            return LLMReply(content=output, usage=usage, cost=cost)
        calls = [
            ToolCall(item["call_id"], item["name"], _arguments(item["arguments"]))
            for item in output
            if item["type"] == "function_call"
        ]
        parsed = None if calls else _parse(output, schema)
        # The whole output goes back on the next turn, including the encrypted reasoning.
        return LLMReply(content=output, tool_calls=calls, parsed=parsed, usage=usage, cost=cost)


def _to_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the conversation from the Anthropic format that the agents use."""
    items: list[dict[str, Any]] = []
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            items += content
        elif isinstance(content, str):
            items.append({"role": "user", "content": content})
        else:
            items += [
                {
                    "type": "function_call_output",
                    "call_id": block["tool_use_id"],
                    "output": block["content"],
                }
                for block in content
            ]
    return items


def _arguments(text: str) -> dict[str, Any]:
    """Without usable arguments the tool answers with an error that the model can correct."""
    try:
        value = json.loads(text or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _parse(output: list[dict[str, Any]], schema: type[BaseModel]) -> BaseModel | None:
    """Read the answer. A refusal has no `output_text`, so it gives None.

    The model sometimes sends a broken answer and then a corrected one as a second message.
    So read each message by itself, the newest first.
    """
    for item in reversed(output):
        if item["type"] != "message":
            continue
        text = "".join(part["text"] for part in item["content"] if part["type"] == "output_text")
        try:
            return schema.model_validate_json(text)
        except ValidationError:
            continue
    return None


def check(settings: Settings, transport: httpx.BaseTransport | None = None) -> str:
    """Ask for the model's details, which is free. Raises if the key or model is wrong."""
    with httpx.Client(transport=transport, timeout=15, headers=auth(settings)) as client:
        response = client.get(f"{settings.openai_url}/models/{settings.llm_model}")
    if response.status_code == 401:
        raise RuntimeError("OpenAI rejected OPENAI_API_KEY")
    if response.status_code == 404:
        raise RuntimeError(f"OpenAI has no model {settings.llm_model} for this key")
    response.raise_for_status()
    return f"{settings.llm_model} on OpenAI"
