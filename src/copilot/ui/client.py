"""API client for the UI. Kept apart from Streamlit so it can be tested."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any
from urllib.parse import quote

import httpx

Event = tuple[str, dict[str, Any]]


def parse_sse(lines: Iterable[str]) -> Iterator[Event]:
    """Turn server-sent event lines into (event, data) pairs."""
    event, data = "message", []
    for line in lines:
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line and data:
            yield event, json.loads("\n".join(data))
            event, data = "message", []


def describe(event: str, data: dict[str, Any]) -> str | None:
    """One line of progress for the user, or None for events that need no line."""
    match event:
        case "started":
            return f"Investigating: {data['alert']}"
        case "collecting":
            return str(data["message"])
        case "plan":
            return f"Supervisor: {data['plan']}"
        case "agent_started":
            return f"Step {data['step']}: {data['agent']} agent started"
        case "tool_call":
            arguments = ", ".join(f"{k}={v}" for k, v in data["arguments"].items())
            return f"{data['agent']} agent called {data['tool']}({arguments})"
        case "findings":
            return f"{data['agent']} agent: {data['summary']}"
        case "review":
            return f"Critic: {data['supported']} supported, {len(data['feedback'])} rejected"
        case "gap":
            return f"Could not check: {data['message']}"
    return None


def _path(incident_id: str) -> str:
    """The id can come from the page's address, so it must not lead to another path."""
    return f"/incidents/{quote(incident_id, safe='')}"


class ApiClient:
    def __init__(self, base_url: str, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=30, transport=transport)

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._http.request(method, path, **kwargs)
        if response.is_error:
            try:
                detail = response.json()["detail"]
            except (ValueError, KeyError):
                detail = response.text
            raise RuntimeError(f"{detail}")
        return response.json()

    def demo(self) -> dict[str, Any]:
        return dict(self._json("GET", "/demo"))

    def scenarios(self) -> list[str]:
        return list(self._json("GET", "/scenarios"))

    def recent(self) -> list[dict[str, Any]]:
        return list(self._json("GET", "/incidents"))

    def start(self, body: dict[str, Any]) -> str:
        return str(self._json("POST", "/incidents", json=body)["id"])

    def get(self, incident_id: str) -> dict[str, Any]:
        return dict(self._json("GET", _path(incident_id)))

    def review(self, incident_id: str, decision: str, reason: str, hypothesis: int) -> None:
        body = {"decision": decision, "reason": reason, "hypothesis": hypothesis}
        self._json("POST", f"{_path(incident_id)}/review", json=body)

    def follow(self, incident_id: str) -> Iterator[Event]:
        with self._http.stream("GET", f"{_path(incident_id)}/stream", timeout=None) as response:
            response.raise_for_status()
            yield from parse_sse(response.iter_lines())
