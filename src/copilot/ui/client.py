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


class SignedOut(RuntimeError):
    """The session ended, so the user has to sign in again."""


class ApiClient:
    """One per visitor, because it keeps the visitor's session token."""

    def __init__(
        self, base_url: str, visitor: str = "", transport: httpx.BaseTransport | None = None
    ) -> None:
        headers = {"X-Forwarded-For": visitor} if visitor else {}
        self._http = httpx.Client(
            base_url=base_url, timeout=30, transport=transport, headers=headers
        )

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._http.request(method, path, **kwargs)
        if response.is_error:
            try:
                detail = response.json()["detail"]
            except (ValueError, KeyError):
                detail = response.text
            if response.status_code == 401 and path != "/login":
                raise SignedOut(f"{detail}")
            raise RuntimeError(f"{detail}")
        return response.json() if response.content else None

    def demo_account(self) -> dict[str, str] | None:
        account: dict[str, str] | None = self._json("GET", "/login")["demo"]
        return account

    def sign_in(self, username: str, password: str) -> dict[str, str]:
        """Returns the username and role."""
        body = {"username": username, "password": password}
        user: dict[str, str] = self._json("POST", "/login", json=body)
        self._http.headers["Authorization"] = f"Bearer {user.pop('token')}"
        return user

    def sign_out(self) -> None:
        self._json("POST", "/logout")

    def services(self) -> list[str]:
        return list(self._json("GET", "/services"))

    def runs(self) -> list[dict[str, Any]]:
        return list(self._json("GET", "/incidents"))

    def service_map(self) -> list[dict[str, Any]]:
        return list(self._json("GET", "/topology"))

    def knowledge(self, kind: str, query: str) -> list[dict[str, Any]]:
        return list(self._json("GET", "/knowledge", params={"kind": kind, "query": query}))

    def audit(self) -> list[dict[str, Any]]:
        return list(self._json("GET", "/audit"))

    def alerts(self) -> list[dict[str, Any]]:
        return list(self._json("GET", "/alerts"))

    def alert(self, alert_id: str) -> dict[str, Any]:
        return dict(self._json("GET", f"/alerts/{_safe(alert_id)}"))

    def add_alert(self, alert: dict[str, Any]) -> str:
        return str(self._json("POST", "/alerts", json=alert)["id"])

    def investigate(self, alert_id: str) -> str:
        return str(self._json("POST", "/incidents", json={"alert_id": alert_id})["id"])

    def get(self, incident_id: str) -> dict[str, Any]:
        return dict(self._json("GET", f"/incidents/{_safe(incident_id)}"))

    def review(self, incident_id: str, decision: str, reason: str, hypothesis: int) -> None:
        body = {"decision": decision, "reason": reason, "hypothesis": hypothesis}
        self._json("POST", f"/incidents/{_safe(incident_id)}/review", json=body)

    def follow(self, incident_id: str) -> Iterator[Event]:
        path = f"/incidents/{_safe(incident_id)}/stream"
        with self._http.stream("GET", path, timeout=None) as response:
            response.raise_for_status()
            yield from parse_sse(response.iter_lines())


def _safe(name: str) -> str:
    """An id can come from the page's address, so it must not lead to another path."""
    return quote(name, safe="")
