"""Claude client, tested against a fake HTTP transport."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest

from copilot.config import ConfigError, Settings
from copilot.llm import LLMError, create_llm
from copilot.llm.anthropic import AnthropicLLM
from copilot.llm.base import LLMReply, Usage
from copilot.llm.pricing import price_for
from copilot.state import CriticReview

Handler = Callable[[httpx2.Request], httpx2.Response]
TOOL = {"name": "get_metric", "description": "d", "input_schema": {"type": "object"}}
ASK: dict[str, Any] = {
    "agent": "critic",
    "system": "s",
    "messages": [{"role": "user", "content": "hi"}],
    "schema": CriticReview,
}


def message(stop: str, *content: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": list(content),
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 100,
            "cache_read_input_tokens": 500,
            "cache_creation_input_tokens": 0,
        },
    }


def client(handler: Handler, **changes: Any) -> AnthropicLLM:
    settings = Settings(**changes)
    http = anthropic.AsyncAnthropic(
        api_key="test",
        max_retries=settings.llm_max_retries,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicLLM(settings, client=http)


def replying(body: dict[str, Any], seen: list[dict[str, Any]] | None = None) -> Handler:
    def handle(request: httpx2.Request) -> httpx2.Response:
        if seen is not None:
            body_sent = json.loads(request.content)
            seen.append({**body_sent, "beta": request.headers.get("anthropic-beta", "")})
        return httpx2.Response(200, json=body)

    return handle


async def test_structured_answer_and_cost() -> None:
    text = {"type": "text", "text": '{"verdicts": []}'}
    seen: list[dict[str, Any]] = []
    reply = await client(replying(message("end_turn", text), seen)).complete(**ASK)
    assert reply.parsed == CriticReview(verdicts=[])
    assert reply.usage == Usage(1000, 100, 500, 0)
    assert reply.cost == pytest.approx((1000 * 4 + 100 * 20 + 500 * 0.2) / 1_000_000)
    sent = seen[0]
    assert sent["model"] == "claude-opus-5-6"
    assert sent["output_config"]["effort"] == "low"
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert sent["fallbacks"] == "default"
    assert "server-side-fallback" in sent["beta"]
    # These are rejected by current models.
    assert not {"temperature", "top_p", "tool_choice", "tools"} & set(sent)


async def test_tool_calls_are_returned() -> None:
    block = {"type": "tool_use", "id": "t1", "name": "get_metric", "input": {"service": "all"}}
    seen: list[dict[str, Any]] = []
    llm = client(replying(message("tool_use", block), seen))
    reply = await llm.complete(**ASK, tools=[TOOL])
    assert [(c.id, c.name, c.arguments) for c in reply.tool_calls] == [
        ("t1", "get_metric", {"service": "all"})
    ]
    assert seen[0]["tool_choice"] == {"type": "auto"}
    assert seen[0]["cache_control"] == {"type": "ephemeral"}
    await llm.complete(**ASK, tools=[TOOL], allow_tools=False)
    assert seen[1]["tool_choice"] == {"type": "none"}


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
async def test_unusable_answers_still_count_their_cost(stop: str) -> None:
    reply: LLMReply = await client(replying(message(stop))).complete(**ASK)
    assert reply.parsed is None
    assert reply.tool_calls == []
    assert reply.cost > 0


async def test_timeout_is_retried_twice() -> None:
    attempts = 0

    def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        raise httpx2.ReadTimeout("slow", request=request)

    with pytest.raises(LLMError, match="timed out"):
        await client(handle).complete(**ASK)
    assert attempts == 3


@pytest.mark.parametrize(
    ("status", "text"), [(401, "credentials"), (400, "HTTP 400"), (404, "HTTP 404")]
)
async def test_http_errors_become_llm_errors(status: int, text: str) -> None:
    body = {"type": "error", "error": {"type": "x", "message": "no"}}
    with pytest.raises(LLMError, match=text):
        await client(lambda _: httpx2.Response(status, json=body)).complete(**ASK)


async def test_invalid_json_becomes_an_llm_error() -> None:
    text = {"type": "text", "text": '{"verdicts": [{"wrong": 1}]}'}
    with pytest.raises(LLMError, match="schema"):
        await client(replying(message("end_turn", text))).complete(**ASK)


async def test_haiku_sends_no_fallback() -> None:
    seen: list[dict[str, Any]] = []
    text = {"type": "text", "text": '{"verdicts": []}'}
    llm = client(replying(message("end_turn", text), seen), llm_model="claude-haiku-5-5")
    await llm.complete(**ASK)
    assert "fallbacks" not in seen[0]


def test_unknown_models_need_a_price() -> None:
    with pytest.raises(ConfigError, match="LLM_PRICE_INPUT"):
        price_for(Settings(), "new-model")
    price = price_for(Settings(llm_price_input=1, llm_price_output=2), "new-model")
    assert price.cost(Usage(1_000_000, 1_000_000)) == 3


def test_provider_comes_from_settings() -> None:
    assert create_llm(Settings(llm_provider="offline")).name == "offline-rules"
