"""Every page except alerts: dashboard, investigations, reviews, map, knowledge and audit trail."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

import streamlit as st

from copilot.ui.client import ApiClient
from copilot.ui.common import (
    STATUSES,
    answer,
    can_write,
    heading,
    service_map,
    show_alert,
    when,
    words,
)
from copilot.ui.diagram import dependents, to_dot

GREEN = "#0e7a5f"
INK = "#51635c"
Bars = list[tuple[str, int]]


# --- Dashboard --------------------------------------------------------------------------


def newest_reports(runs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The newest finished run of each alert, so repeated runs don't count twice."""
    newest: dict[str, dict[str, Any]] = {}
    for run in runs:  # newest first
        if run["outcome"]:
            newest.setdefault(run["alert_id"] or run["id"], run)
    return list(newest.values())


def waiting_for_review(runs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [run for run in runs if run["status"] == "done" and run["alert_id"]]


def top(names: Iterable[str], limit: int = 8) -> Bars:
    """Most common first. Smaller ones are added up, so the bars always match the total."""
    counts = Counter(names).most_common()
    if len(counts) <= limit:
        return counts
    return [*counts[: limit - 1], ("Other", sum(n for _, n in counts[limit - 1 :]))]


def bars(title: str, data: Bars, note: str) -> None:
    with st.container(key=f"card-{title.replace(' ', '-').lower()}"):
        st.markdown(f"**{title}**")
        st.caption(note)
        if not data:
            st.text("Nothing yet.")
            return
        y = {
            "field": "name",
            "type": "nominal",
            "sort": None,
            "title": None,
            "axis": {
                "labelLimit": 220,
                "ticks": False,
                "domain": False,
                "labelPadding": 8,
                "labelColor": INK,
                "labelFontSize": 13,
            },
        }
        # Room after the longest bar for its number
        scale = {"domain": [0, max(count for _, count in data) * 1.15]}
        x = {"field": "count", "type": "quantitative", "axis": None, "scale": scale}
        st.vega_lite_chart(
            {
                "data": {"values": [{"name": name, "count": count} for name, count in data]},
                "height": {"step": 30},
                "encoding": {
                    "y": y,
                    "x": x,
                    "tooltip": [
                        {"field": "name", "title": title},
                        {"field": "count", "title": "Count"},
                    ],
                },
                "layer": [
                    {
                        "mark": {
                            "type": "bar",
                            "color": GREEN,
                            "height": 18,
                            "cornerRadiusEnd": 4,
                        }
                    },
                    {
                        "mark": {
                            "type": "text",
                            "align": "left",
                            "dx": 6,
                            "color": INK,
                            "fontSize": 13,
                        },
                        "encoding": {"text": {"field": "count"}},
                    },
                ],
                "config": {"view": {"stroke": None}},
            },
            width="stretch",
        )


def dashboard(client: ApiClient) -> None:
    alerts, runs = client.alerts(), client.runs()
    reports = newest_reports(runs)
    finished = [run for run in runs if run["cost"] is not None]
    heading("Dashboard", "Alerts, investigations and the causes they found.")
    average = {
        name: sum(run[name] for run in finished) / len(finished) if finished else None
        for name in ("duration_s", "cost")
    }
    tiles: list[tuple[str, str, int | str]] = [
        ("Alerts", "notifications", len(alerts)),
        ("Not investigated", "pending", sum(a["status"] is None for a in alerts)),
        ("Waiting for review", "rate_review", len(waiting_for_review(runs))),
        ("Average time", "timer", _or_dash(average["duration_s"], "{:.0f} s")),
        ("Average cost", "payments", _or_dash(average["cost"], "${:.4f}")),
    ]
    for column, (label, icon, value) in zip(st.columns(len(tiles)), tiles, strict=True):
        column.metric(label, value, icon=f":material/{icon}:")

    severity = Counter(a["alert"]["severity"] for a in alerts)
    status = Counter(a["status"] for a in alerts)
    left, right = st.columns(2)
    with left:
        bars(
            "Alerts by status",
            [(label, status[key]) for key, (label, _) in STATUSES.items() if status[key]],
            "From the newest investigation of each alert",
        )
        bars(
            "Causes found",
            top(
                answer(r) if r["outcome"] != "root_cause_found" else words(r["fault_type"])
                for r in reports
            ),
            "Newest report of each alert, before anyone confirms it",
        )
    with right:
        bars(
            "Alerts by severity",
            [(words(s), severity[s]) for s in ("critical", "warning", "info") if severity[s]],
            "All alerts",
        )
        bars(
            "Services with the most alerts",
            top(a["alert"]["service"] for a in alerts),
            "The service that raised the alert, which is not always the cause",
        )


def _or_dash(value: float | None, pattern: str) -> str:
    return "-" if value is None else pattern.format(value)


# --- Investigations and reviews -----------------------------------------------------------


def investigations(client: ApiClient) -> None:
    heading("Investigations", "Every run of the agents. Select a row to open the report.")
    runs = client.runs()
    labels = ["All", *(label for key, (label, _) in STATUSES.items() if key)]
    wanted = st.selectbox("Status", labels, width=240)
    found = [r for r in runs if wanted in ("All", STATUSES[r["status"]][0])]
    if not found:
        st.info("No investigations match.")
        return
    # The table remembers its selection. A new key clears it, or coming back would reopen the row.
    opened = st.session_state.get("opened", 0)
    chosen = st.dataframe(
        [
            {
                "Alert": run["alert_id"] or "-",
                "Title": run["title"],
                "Status": STATUSES[run["status"]][0],
                "Answer": answer(run),
                "Confidence": None if run["confidence"] is None else run["confidence"] * 100,
                "Cost": run["cost"],
                "Seconds": run["duration_s"],
                "Started by": run["started_by"] or "-",
                "Started": when(run["started_at"]),
            }
            for run in found
        ],
        column_config={
            "Alert": st.column_config.TextColumn(width=90),
            "Confidence": st.column_config.NumberColumn(format="%.0f%%"),
            "Cost": st.column_config.NumberColumn(format="$%.4f"),
            "Seconds": st.column_config.NumberColumn(format="%.0f"),
        },
        hide_index=True,
        placeholder="-",
        key=f"runs-{opened}",
        on_select="rerun",
        selection_mode="single-row",
    )
    for row in chosen.selection.rows:
        if row < len(found) and found[row]["alert_id"]:
            st.session_state.opened = opened + 1
            show_alert(found[row]["alert_id"], found[row]["id"])
            st.rerun()


def reviews(client: ApiClient) -> None:
    heading("Reviews", "A person accepts or rejects what the agents found.")
    runs = client.runs()
    waiting = waiting_for_review(runs)
    decided = [run for run in runs if run["review"]]
    st.subheader(f"Waiting for a decision ({len(waiting)})")
    if not can_write():
        st.caption("Your account can read the reports, but not accept or reject them.")
    if not waiting:
        st.info("Every report has been reviewed.")
    for run in waiting:
        with st.container(key=f"card-review-{run['id']}"):
            what, action = st.columns([5, 1], vertical_alignment="center")
            with what:
                st.caption(f"{run['alert_id']} · {answer(run)}")
                with st.container(key=f"title-{run['id']}"):
                    st.text(run["title"])
                with st.container(key=f"quiet-{run['id']}"):
                    st.text(run["summary"])
            action.button(
                "Review" if can_write() else "View",
                key=f"review-{run['id']}",
                on_click=show_alert,
                args=(run["alert_id"], run["id"]),
                width="stretch",
            )
    st.subheader("Past decisions")
    if not decided:
        st.text("None yet.")
        return
    decided.sort(key=lambda run: run["review"]["at"], reverse=True)
    st.dataframe(
        [
            {
                "Alert": run["alert_id"] or "-",
                "Decision": STATUSES[run["status"]][0],
                "Cause": answer(run),
                "Reason": run["review"]["reason"],
                "By": run["review"]["reviewed_by"] or "-",
                "When": when(run["review"]["at"]),
            }
            for run in decided
        ],
        hide_index=True,
    )


# --- Background information -----------------------------------------------------------------


def services(client: ApiClient) -> None:
    heading(
        "Service map",
        "The online shop that RootSleuth watches, read from Neo4j. An arrow means “needs”.",
    )
    nodes = service_map(client)
    chosen = st.selectbox(
        "What would break if this failed?",
        [node["name"] for node in nodes],
        index=None,
        placeholder="Choose a service or database",
        width=360,
    )
    if chosen:
        node = next(node for node in nodes if node["name"] == chosen)
        with st.container(key="card-impact"):
            st.text(f"Affected: {', '.join(sorted(dependents(nodes, chosen))) or 'nothing else'}")
            st.text(f"Needs: {', '.join(node['depends_on']) or 'nothing'}")
            if node["team"]:
                st.text(f"Team: {node['team']}")
    with st.container(key="card-map"):
        st.graphviz_chart(to_dot(nodes, chosen), width="stretch", alt="Map of services")


def knowledge(client: ApiClient) -> None:
    heading("Knowledge", "The runbooks and past incidents that the agents can search.")
    names = {"Runbooks": "runbooks", "Past incidents": "incidents"}
    kind = st.segmented_control("Show", list(names), default="Runbooks", required=True)
    query = st.text_input("Search", placeholder="memory growth", max_chars=200)
    found = client.knowledge(names[kind or "Runbooks"], query.strip())
    if not found:
        st.info("Nothing matches.")
    for number, item in enumerate(found):
        title, _, body = re.sub(r"^#+ ", "", item["content"], flags=re.MULTILINE).partition("\n")
        place = "All services" if item["service"] == "all" else item["service"]
        with st.container(key=f"card-text-{number}"):
            with st.container(key=f"title-text-{number}"):
                st.text(title)
            if body.strip():
                st.text(body.strip())
            with st.container(key=f"quiet-text-{number}"):
                st.text(f"{item['source']}, {place}")


def audit(client: ApiClient) -> None:
    heading("Audit trail", "Who changed something, and when. No IP addresses are stored.")
    if not can_write():
        st.caption("Sign-ins are hidden from the demo account.")
    events = client.audit()
    if not events:
        st.info("Nothing has been recorded yet.")
        return
    st.dataframe(
        [
            {
                "When": when(event["at"]),
                "Who": event["actor"],
                "What": words(event["action"]),
                "Alert or account": event["subject"] or "",
                "Details": event["detail"] or "",
            }
            for event in events
        ],
        hide_index=True,
    )
