"""A rule-based stand-in for an LLM (LLM_PROVIDER=offline).

It drives the real workflow, tools and databases without a key or any cost, which is useful for
demos and smoke tests. Its scores say nothing about how well an LLM would do.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

from copilot.llm.base import LLMReply, ToolCall, Usage
from copilot.state import FaultType, Outcome

FIRST_CALLS: dict[str, tuple[tuple[str, dict[str, Any]], ...]] = {
    "get_metric": (("get_metric", {"service": "all", "metric": "all"}),),
    "search_logs": (
        ("search_logs", {"service": "all", "query": ""}),
        ("search_logs", {"service": "all", "query": "error timeout refused exception memory pool"}),
    ),
    "get_recent_changes": (("get_recent_changes", {"service": "all"}),),
    "get_trace_problems": (("get_trace_problems", {"service": "all"}),),
    "search_runbooks": (("search_runbooks", {"query": "$alert"}),),
    "find_similar_incidents": (("find_similar_incidents", {"query": "$alert"}),),
}

METRIC = re.compile(
    r"^(\S+) (\w+): baseline \S+, (peak|low) \S+, abnormal since (\d\d):(\d\d) UTC(, climbing)?"
)
LOG = re.compile(r"^(\S+) logged (\d+) times \((new|.*?)[^)]*\), first (\d\d):(\d\d) UTC: (.*)$")
CHANGE = re.compile(r"^(Deployment|Configuration change).*? to (\S+) at (\d\d):(\d\d) UTC")
TRACE = re.compile(r"^(\S+) .*?: \d+ of \d+ calls (failed|slow), median \d+ ms, (\d+) deepest")
WAITING_FOR = re.compile(r"(?:calling|waiting for|from) ([a-z][a-z-]+)")

MEMORY_WORDS = re.compile(r"heap|out of memory|garbage collect|OOM", re.I)
POOL_WORDS = re.compile(r"pool|available connection|too many clients", re.I)
TIMEOUT_WORDS = re.compile(r"deadline exceeded|timed? ?out", re.I)
SETTING_WORDS = re.compile(
    r"unknown host|no such host|authentication|unauthorized|invalid value|missing required|refused",
    re.I,
)
CODE_WORDS = re.compile(r"exception|undefined|null|panic|TypeError|KeyError|unhandled", re.I)


class OfflineLLM:
    name = "offline-rules"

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
        context = json.loads(messages[0]["content"])
        size = sum(len(str(message["content"])) for message in messages) // 4
        usage = Usage(input_tokens=size, output_tokens=100)
        if tools and allow_tools and len(messages) == 1 and agent != "critic":
            calls = _first_calls(tools, context["alert"])
            content = [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in calls
            ]
            return LLMReply(content=content, tool_calls=calls, usage=usage)
        answer = self._answer(agent, context, _tool_items(messages))
        return LLMReply(
            content=[{"type": "text", "text": json.dumps(answer)}],
            parsed=schema.model_validate(answer),
            usage=usage,
        )

    def _answer(
        self, agent: str, context: dict[str, Any], items: list[dict[str, str]]
    ) -> dict[str, Any]:
        if agent == "supervisor":
            return _supervise(context)
        if agent == "single":
            return {**_conclude(items), "summary": "Concluded by fixed rules."}
        if agent == "critic":
            return {"verdicts": [_review(h) for h in context["hypotheses"]]}
        if agent == "judge":
            return {"supported": bool(context["evidence"]), "reason": "Checked by a fixed rule."}
        findings = [{"statement": i["summary"], "evidence_ids": [i["id"]]} for i in items[:12]]
        return {"findings": findings, "summary": f"{len(findings)} observations."}


def _first_calls(tools: list[dict[str, Any]], alert: dict[str, Any]) -> list[ToolCall]:
    query = f"{alert['title']} {alert['description']}"
    planned = [call for tool in tools for call in FIRST_CALLS.get(tool["name"], ())]
    return [
        ToolCall(
            id=f"call_{number}",
            name=name,
            arguments={k: query if v == "$alert" else v for k, v in arguments.items()},
        )
        for number, (name, arguments) in enumerate(planned)
    ]


def _tool_items(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    items: dict[str, dict[str, str]] = {}
    for message in messages[1:]:
        if message["role"] != "user" or not isinstance(message["content"], list):
            continue
        for block in message["content"]:
            try:
                found = json.loads(block["content"]).get("items", [])
            except (ValueError, KeyError, AttributeError):
                continue
            for item in found:
                items.setdefault(item["id"], {"id": item["id"], "summary": item["summary"]})
    return list(items.values())


def _supervise(context: dict[str, Any]) -> dict[str, Any]:
    if not context["reports"] and not context["must_conclude"]:
        question = f"What explains this alert: {context['alert']['title']}?"
        agents = ("metrics", "logs", "topology", "knowledge")
        return {
            "action": "investigate",
            "plan": "Ask every specialist about the whole system.",
            "tasks": [{"agent": agent, "question": question} for agent in agents],
            "outcome": None,
            "hypotheses": [],
        }
    return {
        "action": "conclude",
        "plan": "Conclude from the reports.",
        "tasks": [],
        **_conclude(context["evidence"]),
    }


def _review(hypothesis: dict[str, Any]) -> dict[str, Any]:
    leads = ("runbook/", "incident/")
    supported = any(not i.startswith(leads) for i in hypothesis["evidence_ids"])
    reason = "Cites evidence from this incident." if supported else "Cites only leads."
    return {"hypothesis": hypothesis["index"], "supported": supported, "reason": reason}


def _conclude(evidence: Iterable[dict[str, str]]) -> dict[str, Any]:
    items = list(evidence)
    scores = _score(items)
    ranked = sorted(scores.items(), key=lambda pair: -pair[1][0])[:3]
    hypotheses = [
        {
            "service": service,
            "fault_type": fault.value,
            "cause": f"The evidence fits {fault.value.replace('_', ' ')} in {service}.",
            "confidence": round(min(0.9, score / 6), 2),
            "evidence_ids": list(dict.fromkeys(ids))[:6],
            "next_step": f"Ask the team that owns {service} to confirm.",
        }
        for (service, fault), (score, ids) in ranked
        if score >= 2
    ]
    if hypotheses:
        outcome = Outcome.ROOT_CAUSE_FOUND
    elif any(item["id"].startswith("metric/") for item in items):
        outcome = Outcome.NO_FAULT_FOUND
    else:
        outcome = Outcome.INCONCLUSIVE
    return {"outcome": outcome.value, "hypotheses": hypotheses}


def _score(items: list[dict[str, str]]) -> dict[tuple[str, FaultType], tuple[float, list[str]]]:
    points: dict[tuple[str, FaultType], float] = defaultdict(float)
    cited: dict[tuple[str, FaultType], list[str]] = defaultdict(list)
    onset: dict[str, int] = {}
    changes: list[tuple[str, FaultType, int, str]] = []

    def add(service: str, fault: FaultType, value: float, item_id: str) -> None:
        points[service, fault] += value
        cited[service, fault].append(item_id)

    for item in items:
        item_id, summary = item["id"], item["summary"]
        if match := METRIC.match(summary):
            service, metric, _, hour, minute, climbing = match.groups()
            if metric == "error_rate":
                onset[service] = int(hour) * 60 + int(minute)
            if metric == "memory_mb" and climbing:
                add(service, FaultType.MEMORY_LEAK, 3, item_id)
            elif metric == "db_connections":
                add(service, FaultType.CONNECTION_POOL_EXHAUSTION, 2, item_id)
            elif metric == "latency_p95_ms":
                add(service, FaultType.DEPENDENCY_TIMEOUT, 0.5, item_id)
        elif match := LOG.match(summary):
            service, _, novelty, hour, minute, text = match.groups()
            if novelty != "new":
                continue
            onset.setdefault(service, int(hour) * 60 + int(minute))
            if MEMORY_WORDS.search(text):
                add(service, FaultType.MEMORY_LEAK, 2, item_id)
            elif POOL_WORDS.search(text):
                add(service, FaultType.CONNECTION_POOL_EXHAUSTION, 3, item_id)
            elif TIMEOUT_WORDS.search(text) and (target := WAITING_FOR.search(text)):
                add(target.group(1), FaultType.DEPENDENCY_TIMEOUT, 1.5, item_id)
            elif SETTING_WORDS.search(text):
                add(service, FaultType.MISCONFIGURATION, 2, item_id)
            elif CODE_WORDS.search(text):
                add(service, FaultType.BAD_DEPLOYMENT, 2, item_id)
        elif match := CHANGE.match(summary):
            kind, service, hour, minute = match.groups()
            deployed = kind == "Deployment"
            fault = FaultType.BAD_DEPLOYMENT if deployed else FaultType.MISCONFIGURATION
            changes.append((service, fault, int(hour) * 60 + int(minute), item_id))
        elif match := TRACE.match(summary):
            service, kind, deepest = match.groups()
            if int(deepest) and kind == "slow":
                add(service, FaultType.DEPENDENCY_TIMEOUT, 1.5, item_id)
    for service, fault, at, item_id in changes:
        if service in onset and -1 <= onset[service] - at <= 8 and (service, fault) in points:
            add(service, fault, 2, item_id)
    return {key: (points[key], cited[key]) for key in points}
