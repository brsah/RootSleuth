"""OpenAI for answers and embeddings, against a fake HTTP transport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from copilot.agents import single
from copilot.config import ConfigError, Settings
from copilot.llm import LLMError, create_llm, openai
from copilot.llm.openai import OpenAILLM
from copilot.state import Alert, Conclusion, CriticReview, Outcome
from copilot.vector.embeddings import OpenAIEmbedder, create_embedder
from tests.fakes import FakeServers, make_runtime

ENV = {"LLM_PROVIDER": "openai", "EMBEDDING_PROVIDER": "openai", "OPENAI_API_KEY": "secret-key"}
TOOL = {"name": "get_metric", "description": "d", "input_schema": {"type": "object"}}
ASK: dict[str, Any] = {
    "agent": "critic",
    "system": "You review.",
    "messages": [{"role": "user", "content": "hi"}],
    "schema": CriticReview,
}
REASONING = {"type": "reasoning", "id": "r1", "summary": [], "encrypted_content": "abc"}
QUOTA = {"error": {"code": "insufficient_quota", "message": "You exceeded your quota"}}


def says(text: str) -> dict[str, Any]:
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


def call(number: int, name: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc{number}",
        "call_id": f"c{number}",
        "name": name,
        "arguments": arguments,
    }


def body(*output: dict[str, Any], status: str = "completed") -> dict[str, Any]:
    usage = {
        "input_tokens": 1000,
        "input_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 200},
        "output_tokens": 100,
    }
    return {"status": status, "output": list(output), "usage": usage}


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

    def llm(self) -> OpenAILLM:
        transport = httpx.MockTransport(self)
        return OpenAILLM(Settings.from_env(ENV), transport=transport, backoff_s=0)


# --- Settings -------------------------------------------------------------------


def test_one_key_is_enough() -> None:
    settings = Settings.from_env(ENV)
    assert settings.llm_model == settings.llm_judge_model == "gpt-6-luna"
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_dim == 384  # the size the database already uses
    assert isinstance(create_llm(settings), OpenAILLM)
    assert isinstance(create_embedder(settings), OpenAIEmbedder)
    assert "secret-key" not in repr(settings)


def test_a_missing_key_is_explained() -> None:
    settings = Settings.from_env({**ENV, "OPENAI_API_KEY": ""})
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        create_llm(settings)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        create_embedder(settings)


# --- Answers and tools ------------------------------------------------------------


async def test_answer_and_cost() -> None:
    server = Server(body(REASONING, says('{"verdicts": []}')))
    reply = await server.llm().complete(**ASK)
    assert reply.parsed == CriticReview(verdicts=[])
    assert reply.usage.total == 1100
    # 500 normal, 300 cached and 200 written input tokens, 100 output tokens
    dollars = (500 * 0.10 + 300 * 0.01 + 200 * 0.125 + 100 * 0.50) / 1_000_000
    assert reply.cost == pytest.approx(dollars)
    sent = server.bodies[0]
    assert str(server.requests[0].url) == "https://api.openai.com/v1/responses"
    assert server.requests[0].headers["authorization"] == "Bearer secret-key"
    assert (sent["model"], sent["instructions"]) == ("gpt-6-luna", "You review.")
    assert sent["reasoning"] == {"effort": "low"}
    assert sent["store"] is False
    assert sent["text"]["format"]["schema"] == CriticReview.model_json_schema()
    assert sent["input"] == [{"role": "user", "content": "hi"}]
    assert "tools" not in sent


async def test_tool_calls_and_the_next_turn() -> None:
    first = [REASONING, call(0, "get_metric", '{"service": "all"}')]
    server = Server(body(*first), body(says('{"verdicts": []}')))
    llm = server.llm()
    reply = await llm.complete(**ASK, tools=[TOOL])
    assert [(c.id, c.name, c.arguments) for c in reply.tool_calls] == [
        ("c0", "get_metric", {"service": "all"})
    ]
    result = {"type": "tool_result", "tool_use_id": "c0", "content": "data", "is_error": False}
    messages = [
        *ASK["messages"],
        {"role": "assistant", "content": reply.content},
        {"role": "user", "content": [result]},
    ]
    await llm.complete(**{**ASK, "messages": messages}, tools=[TOOL], allow_tools=False)
    one, two = server.bodies
    assert one["tools"][0]["name"] == "get_metric"
    assert one["tools"][0]["strict"] is False
    assert (one["tool_choice"], two["tool_choice"]) == ("auto", "none")
    # Reasoning must go back unchanged, together with the call and its result.
    assert two["input"][1:3] == first
    assert two["input"][3] == {"type": "function_call_output", "call_id": "c0", "output": "data"}


async def test_an_agent_completes_its_tool_loop(alert: Alert) -> None:
    done = Conclusion(outcome=Outcome.INCONCLUSIVE, hypotheses=[], summary="ok")
    server = Server(
        body(call(0, "get_metric", "not json")),
        body(call(1, "get_metric", '{"service": "all"}'), call(2, "search_logs", '{"query": ""}')),
        body(says(done.model_dump_json())),
    )
    servers = FakeServers()
    runtime, _ = make_runtime(server.llm(), servers)
    run = await single.run(runtime, alert, ["metrics", "logs"])
    assert run.answer == done
    assert dict(servers.calls) == {"metrics": 1, "logs": 1}
    assert runtime.budget.cost > 0


@pytest.mark.parametrize("second", ['{"verdicts": []}', '{"verdicts": []} stray'])
async def test_a_corrected_answer_in_a_second_message(second: str) -> None:
    """The model sometimes adds stray text to one message and sends the answer twice."""
    first = '{"verdicts": []} stray' if second.endswith("}") else '{"verdicts": []}'
    result = await Server(body(says(first), says(second))).llm().complete(**ASK)
    assert result.parsed is not None
    assert result.parsed.model_dump() == {"verdicts": []}


@pytest.mark.parametrize(
    "reply",
    [
        body(says('{"verdicts": ['), status="incomplete"),
        body({"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}),
        body(says("plain text")),
        body(),
    ],
)
async def test_unusable_answers_still_count_their_cost(reply: dict[str, Any]) -> None:
    result = await Server(reply).llm().complete(**ASK)
    assert result.parsed is None
    assert result.tool_calls == []
    assert result.cost > 0


@pytest.mark.parametrize(
    ("reply", "attempts", "text"),
    [
        (httpx.ReadTimeout("slow"), 3, "timed out"),
        (httpx.Response(429), 3, "rate limited"),
        (httpx.Response(429, json=QUOTA), 1, "no credit left"),
        (httpx.Response(503), 3, "HTTP 503"),
        (httpx.Response(400, text="bad effort"), 1, "bad effort"),
        (httpx.Response(401), 1, "credentials"),
        (httpx.Response(404), 1, "no model gpt-6-luna"),
        (httpx.Response(200, json={}), 1, "could not be read"),
    ],
)
async def test_failures(reply: httpx.Response | Exception, attempts: int, text: str) -> None:
    server = Server(reply)
    with pytest.raises(LLMError, match=text) as error:
        await server.llm().complete(**ASK)
    assert len(server.requests) == attempts
    assert "secret-key" not in str(error.value)


@pytest.mark.parametrize(("status", "text"), [(401, "OPENAI_API_KEY"), (404, "no model")])
def test_doctor_explains_a_wrong_key_or_model(status: int, text: str) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(status))
    with pytest.raises(RuntimeError, match=text):
        openai.check(Settings.from_env(ENV), transport)


def test_doctor_accepts_a_working_key() -> None:
    server = Server({"id": "gpt-6-luna"})
    assert "gpt-6-luna" in openai.check(Settings.from_env(ENV), httpx.MockTransport(server))
    assert server.requests[0].method == "GET"  # free of charge


# --- Embeddings ---------------------------------------------------------------------


def embedder(server: Server) -> OpenAIEmbedder:
    return OpenAIEmbedder(Settings.from_env(ENV), httpx.MockTransport(server), backoff_s=0)


def vectors(*numbers: int) -> dict[str, Any]:
    return {"data": [{"index": i, "embedding": [float(i)] * 384} for i in numbers]}


def test_embeddings_keep_their_order_and_size() -> None:
    server = Server(vectors(2, 0, 1))
    result = embedder(server).embed(["a", "", "x" * 9000])
    assert [vector[0] for vector in result] == [0, 1, 2]
    assert len(result[0]) == 384
    sent = server.bodies[0]
    assert (sent["model"], sent["dimensions"]) == ("text-embedding-3-small", 384)
    assert sent["input"][:2] == ["a", " "]
    assert len(sent["input"][2]) == 8000


def test_many_texts_are_sent_in_batches() -> None:
    server = Server(vectors(*range(256)), vectors(*range(44)))
    assert len(embedder(server).embed(["text"] * 300)) == 300
    assert [len(sent["input"]) for sent in server.bodies] == [256, 44]
    assert embedder(server).embed([]) == []


def test_embedding_retries() -> None:
    server = Server(httpx.ConnectError("no"), httpx.Response(429), vectors(0))
    assert len(embedder(server).embed(["a"])) == 1
    for reply, attempts in ((httpx.Response(500), 3), (httpx.Response(429, json=QUOTA), 1)):
        server = Server(reply)
        with pytest.raises(httpx.HTTPStatusError):
            embedder(server).embed(["a"])
        assert len(server.requests) == attempts
