"""Qwen through Ollama and other OpenAI-compatible services, against a fake HTTP transport."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from copilot.agents import single
from copilot.config import ConfigError, Settings
from copilot.llm import LLMError, create_llm, ollama
from copilot.llm.openai_compatible import OpenAICompatibleLLM
from copilot.state import Alert, Conclusion, CriticReview, Outcome
from tests.fakes import FakeServers, make_runtime

TOOL = {"name": "get_metric", "description": "d", "input_schema": {"type": "object"}}
ASK: dict[str, Any] = {
    "agent": "critic",
    "system": "You review.",
    "messages": [{"role": "user", "content": "hi"}],
    "schema": CriticReview,
}
EMPTY = '{"verdicts": []}'
OLLAMA = {"LLM_PROVIDER": "ollama"}
HOSTED = {
    "LLM_PROVIDER": "openai_compatible",
    "LLM_BASE_URL": "https://example.test/api/v1/",
    "LLM_API_KEY": "secret-key",
    "LLM_MODEL": "qwen/some-model",
    "LLM_PRICE_INPUT": "1",
    "LLM_PRICE_OUTPUT": "2",
}


def says(text: str, *calls: tuple[str, str]) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
            for i, (n, a) in enumerate(calls)
        ]
    usage = {"prompt_tokens": 100, "completion_tokens": 10}
    return {"choices": [{"message": message}], "usage": usage}


class Server:
    """Plays back replies and keeps every request."""

    def __init__(self, *replies: dict[str, Any] | httpx.Response | Exception) -> None:
        self._replies = list(replies)
        self.requests: list[httpx.Request] = []

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    def llm(self, env: dict[str, str] = OLLAMA) -> OpenAICompatibleLLM:
        settings = Settings.from_env(env)
        return OpenAICompatibleLLM(settings, transport=httpx.MockTransport(self), backoff_s=0)


# --- Settings -------------------------------------------------------------------


def test_ollama_needs_no_other_setting() -> None:
    settings = Settings.from_env(OLLAMA)
    assert settings.llm_model == settings.llm_judge_model == "qwen3:4b-instruct"
    assert settings.llm_timeout_s > 45
    assert settings.max_seconds > 180
    assert create_llm(settings).name == "qwen3:4b-instruct"


def test_own_values_win_over_provider_defaults() -> None:
    settings = Settings.from_env({**OLLAMA, "LLM_MODEL": "qwen3.5:9b", "MAX_SECONDS": "60"})
    assert (settings.llm_model, settings.llm_judge_model) == ("qwen3.5:9b", "qwen3.5:9b")
    assert settings.max_seconds == 60


def test_claude_stays_the_default() -> None:
    settings = Settings.from_env({})
    assert (settings.llm_provider, settings.llm_model) == ("anthropic", "claude-opus-5-6")
    assert (settings.llm_timeout_s, settings.max_seconds) == (45, 180)


@pytest.mark.parametrize("missing", ["LLM_BASE_URL", "LLM_MODEL", "LLM_PRICE_INPUT"])
def test_hosted_services_need_their_settings(missing: str) -> None:
    env = {name: value for name, value in HOSTED.items() if name != missing}
    with pytest.raises(ConfigError, match=missing):
        create_llm(Settings.from_env(env))


# --- Requests and replies ---------------------------------------------------------


async def test_answer_without_tools_uses_the_schema() -> None:
    server = Server(says(EMPTY))
    reply = await server.llm().complete(**ASK)
    assert reply.parsed == CriticReview(verdicts=[])
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.cost) == (100, 10, 0)
    body = server.bodies[0]
    assert str(server.requests[0].url) == "http://localhost:11434/v1/chat/completions"
    assert "authorization" not in server.requests[0].headers
    assert body["model"] == "qwen3:4b-instruct"
    assert body["reasoning_effort"] == "none"
    assert body["response_format"]["json_schema"]["schema"] == CriticReview.model_json_schema()
    assert body["messages"][0]["content"].startswith("You review.")
    assert '"verdicts"' in body["messages"][0]["content"]
    assert body["messages"][1] == {"role": "user", "content": "hi"}


async def test_tool_calls_and_their_results() -> None:
    server = Server(says("", ("get_metric", '{"service": "all"}')), says(EMPTY))
    llm = server.llm()
    reply = await llm.complete(**ASK, tools=[TOOL])
    assert [(c.id, c.name, c.arguments) for c in reply.tool_calls] == [
        ("c0", "get_metric", {"service": "all"})
    ]
    first = server.bodies[0]
    assert first["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert "response_format" not in first  # it would stop the model from calling tools
    result = {"type": "tool_result", "tool_use_id": "c0", "content": "data", "is_error": False}
    messages = [
        *ASK["messages"],
        {"role": "assistant", "content": reply.content},
        {"role": "user", "content": [result]},
    ]
    final = await llm.complete(**{**ASK, "messages": messages}, tools=[TOOL])
    assert final.parsed == CriticReview(verdicts=[])
    sent = server.bodies[1]["messages"]
    assert sent[2]["tool_calls"][0]["id"] == "c0"
    assert sent[3] == {"role": "tool", "tool_call_id": "c0", "content": "data"}


async def test_tools_are_left_out_when_the_model_must_answer() -> None:
    server = Server(says(EMPTY))
    await server.llm().complete(**ASK, tools=[TOOL], allow_tools=False)
    assert "tools" not in server.bodies[0]
    assert "response_format" in server.bodies[0]


async def test_plain_text_is_asked_again_in_the_right_format() -> None:
    server = Server(says("Everything looks fine."), says(EMPTY))
    reply = await server.llm().complete(**ASK, tools=[TOOL])
    assert reply.parsed == CriticReview(verdicts=[])
    assert reply.usage.input_tokens == 200  # both requests count
    assert "tools" not in server.bodies[1]


@pytest.mark.parametrize(
    "text",
    [
        f"```json\n{EMPTY}\n```",
        f"<think>maybe {{x}}</think>{EMPTY}",
        f"Here is my answer: {EMPTY}",
    ],
)
async def test_wrapped_answers_are_read(text: str) -> None:
    assert (await Server(says(text)).llm().complete(**ASK)).parsed == CriticReview(verdicts=[])


@pytest.mark.parametrize("text", ["", "no json", '{"verdicts": 1}', "}{"])
async def test_unusable_answers_still_count_their_tokens(text: str) -> None:
    reply = await Server(says(text)).llm().complete(**ASK)
    assert reply.parsed is None
    assert reply.usage.total == 110


@pytest.mark.parametrize("arguments", ["not json", "[1]", ""])
async def test_broken_arguments_become_an_empty_call(arguments: str) -> None:
    reply = await Server(says("", ("get_metric", arguments))).llm().complete(**ASK, tools=[TOOL])
    assert reply.tool_calls[0].arguments == {}
    assert reply.content["tool_calls"][0]["function"]["arguments"] == "{}"


async def test_hosted_service_gets_the_key_and_has_a_cost() -> None:
    server = Server(says(EMPTY))
    reply = await server.llm({**HOSTED, "LLM_THINKING": "true"}).complete(**ASK)
    assert str(server.requests[0].url) == "https://example.test/api/v1/chat/completions"
    assert server.requests[0].headers["authorization"] == "Bearer secret-key"
    assert "reasoning_effort" not in server.bodies[0]
    assert reply.cost == pytest.approx(120 / 1_000_000)
    assert "secret-key" not in repr(Settings.from_env(HOSTED))


# --- Failures -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "attempts", "text"),
    [
        (httpx.ReadTimeout("slow"), 3, "timed out"),
        (httpx.ConnectError("no"), 3, "could not be reached"),
        (httpx.ReadError("cut"), 3, "lost"),
        (httpx.Response(429), 3, "rate limited"),
        (httpx.Response(500), 3, "HTTP 500"),
        (httpx.Response(401), 1, "credentials"),
        (httpx.Response(404), 1, "make model"),
        (httpx.Response(200, text="oops"), 1, "could not be read"),
    ],
)
async def test_failures(reply: httpx.Response | Exception, attempts: int, text: str) -> None:
    server = Server(reply)
    with pytest.raises(LLMError, match=text):
        await server.llm().complete(**ASK)
    assert len(server.requests) == attempts


async def test_a_short_failure_is_retried() -> None:
    server = Server(httpx.Response(503), says(EMPTY))
    assert (await server.llm().complete(**ASK)).parsed is not None


# --- With the agents ------------------------------------------------------------------


async def test_an_agent_completes_its_tool_loop(alert: Alert) -> None:
    done = Conclusion(outcome=Outcome.INCONCLUSIVE, hypotheses=[], summary="ok")
    server = Server(
        says("", ("get_metric", '{"wrong": 1}')),
        says("", ("get_metric", '{"service": "all"}'), ("search_logs", '{"query": "x"}')),
        says(done.model_dump_json()),
    )
    servers = FakeServers()
    runtime, _ = make_runtime(server.llm(), servers)
    run = await single.run(runtime, alert, ["metrics", "logs"])
    assert run.answer == done
    assert dict(servers.calls) == {"metrics": 1, "logs": 1}
    roles = [message["role"] for message in server.bodies[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "tool"]


# --- Ollama setup -----------------------------------------------------------------------


def transport(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def test_pull_shows_progress_once_per_step() -> None:
    lines = [
        {"status": "pulling manifest"},
        {"status": "pulling abc", "total": 100, "completed": 11},
        {"status": "pulling abc", "total": 100, "completed": 12},
        {"status": "success"},
    ]
    seen: list[Any] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, text="\n".join(json.dumps(line) for line in lines))

    shown: list[str] = []
    ollama.pull(Settings.from_env(OLLAMA), shown.append, transport(handle))
    assert seen == [{"model": "qwen3:4b-instruct"}]  # the judge uses the same model
    assert [text.split(": ")[1] for text in shown] == [
        "pulling manifest",
        "pulling abc 10%",
        "success",
    ]


def test_pull_reports_an_unknown_model() -> None:
    reply = httpx.Response(200, text=json.dumps({"error": "file does not exist"}))
    with pytest.raises(RuntimeError, match="file does not exist"):
        ollama.pull(Settings.from_env(OLLAMA), lambda _: None, transport(lambda _: reply))


def check(context: int, status: int = 200) -> str:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            return httpx.Response(status, json={})
        models = [{"name": "qwen3:4b-instruct", "context_length": context}]
        return httpx.Response(200, json={"models": models})

    return ollama.check(Settings.from_env(OLLAMA), transport(handle))


def test_doctor_checks_the_model_and_its_context() -> None:
    assert "16384" in check(16384)
    with pytest.raises(RuntimeError, match="OLLAMA_CONTEXT_LENGTH"):
        check(4096)
    with pytest.raises(RuntimeError, match="make model"):
        check(0, status=404)
