"""Words, colours and navigation shared by all pages."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import streamlit as st

from copilot.ui.client import ApiClient

Color = Literal["blue", "orange", "green", "red", "gray", "violet"]
STATUSES: dict[str | None, tuple[str, Color]] = {
    None: ("Open", "blue"),
    "running": ("Investigating", "orange"),
    "done": ("Needs review", "violet"),
    "accepted": ("Accepted", "green"),
    "rejected": ("Rejected", "gray"),
    "failed": ("Failed", "red"),
}
SEVERITIES: dict[str, Color] = {"critical": "red", "warning": "orange", "info": "gray"}
OUTCOMES = {
    "root_cause_found": "Root cause found",
    "no_fault_found": "No fault found",
    "inconclusive": "Inconclusive",
}


def words(name: str) -> str:
    return name.replace("_", " ").capitalize()


def when(value: str) -> str:
    return f"{datetime.fromisoformat(value):%d %b %Y, %H:%M} UTC"


def heading(title: str, note: str = "") -> None:
    with st.container(key="page-head"):
        st.header(title)
        if note:
            st.caption(note)


def answer(run: dict[str, Any]) -> str:
    """The cause in a few words, or why there is none."""
    if run["outcome"] == "root_cause_found" and run["fault_type"]:
        return f"{words(run['fault_type'])} in {run['cause_service']}"
    return OUTCOMES.get(run["outcome"], "")


def can_write() -> bool:
    return bool(st.session_state.user["role"] == "user")


def show(page: str | None = None, **choice: str) -> None:
    """Open a page. The address keeps the choice."""
    st.query_params.clear()
    if page:
        st.query_params["page"] = page
    for name, value in choice.items():
        st.query_params[name] = value


def show_alert(alert_id: str, run_id: str | None = None) -> None:
    show("alerts", alert=alert_id, **({"run": run_id} if run_id else {}))


def service_map(client: ApiClient) -> list[dict[str, Any]]:
    """Services don't change during a visit, so each visitor loads the map once."""
    if "service_map" not in st.session_state:
        st.session_state.service_map = client.service_map()
    nodes: list[dict[str, Any]] = st.session_state.service_map
    return nodes
