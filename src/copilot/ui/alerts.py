"""Alerts: the list, one alert with its investigations, and the form for a new one.

Text from users and models is shown with `st.text`, which never renders it as markup.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import streamlit as st

from copilot.ui.client import ApiClient, describe
from copilot.ui.common import (
    OUTCOMES,
    SEVERITIES,
    STATUSES,
    can_write,
    service_map,
    show,
    show_alert,
    when,
    words,
)
from copilot.ui.diagram import to_dot

PAGE_SIZE = 10
NEW = "new"
SOURCES = {
    "simulated": "Simulated incident",
    "recorded": "Recorded from the demo shop",
    "live": "Added by a user",
}


def investigate_button(client: ApiClient, alert: dict[str, Any], *, primary: bool = False) -> None:
    """Every alert has one. The demo account sees it, but can't use it."""
    running = alert["status"] == "running"
    if st.button(
        "Investigate" if alert["status"] is None else "Investigate again",
        key=f"investigate-{alert['id']}",
        type="primary" if primary else "secondary",
        disabled=running or not can_write(),
        help=None if can_write() else "The demo account can only read",
        width="stretch",
    ):
        client.investigate(alert["id"])
        show_alert(alert["id"])
        st.rerun()


def alert_list(client: ApiClient) -> None:
    alerts = client.alerts()
    title, action = st.columns([4, 1], vertical_alignment="center")
    title.header("Alerts")
    if can_write():
        action.button("New alert", on_click=show, args=(NEW,), width="stretch")
    search, status, service = st.columns([2, 1, 1])
    query = search.text_input("Search", placeholder="AL-1001 or payment").strip().lower()
    names = {label: key for key, (label, _) in STATUSES.items()}
    wanted = status.selectbox("Status", ["All", *names])
    owner = service.selectbox("Service", ["All", *sorted({a["alert"]["service"] for a in alerts})])
    found = [
        a
        for a in alerts
        if query in f"{a['id']} {a['alert']['title']} {a['summary'] or ''}".lower()
        and wanted in ("All", STATUSES[a["status"]][0])
        and owner in ("All", a["alert"]["service"])
    ]
    if not found:
        st.info("No alerts match.")
        return
    pages = (len(found) - 1) // PAGE_SIZE + 1
    page = 1
    if pages > 1:
        page = int(st.number_input(f"Page (of {pages})", 1, pages, width=160))
    for alert in found[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]:
        alert_row(client, alert)


def alert_row(client: ApiClient, item: dict[str, Any]) -> None:
    alert = item["alert"]
    with st.container(border=True):
        what, state, actions = st.columns([5, 2, 2], vertical_alignment="center")
        with what:
            st.markdown(f"**{item['id']}**")
            st.text(alert["title"])
            if item["summary"]:
                st.caption("Answer")
                st.text(item["summary"])
        with state:
            badges(item)
        with actions:
            st.button(
                "View",
                key=f"view-{item['id']}",
                on_click=show_alert,
                args=(item["id"],),
                width="stretch",
            )
            investigate_button(client, item)


def badges(item: dict[str, Any]) -> None:
    label, color = STATUSES[item["status"]]
    st.badge(label, color=color)
    severity = item["alert"]["severity"]
    st.badge(words(severity), color=SEVERITIES[severity])


def new_alert(client: ApiClient) -> None:
    st.header("New alert")
    st.write(
        "The alert is saved with its own number, and you can investigate it from its page. "
        "RootSleuth then reads live data, so the demo shop must be connected. "
        "Without it, the report lists the missing data."
    )
    with st.form("new-alert"):
        title = st.text_input("Title", placeholder="High error rate on checkout", max_chars=300)
        service = st.selectbox("Service", client.services())
        severity = st.selectbox("Severity", list(SEVERITIES), format_func=words)
        description = st.text_area("Description", max_chars=4000)
        saved = st.form_submit_button("Save alert", type="primary")
    if not saved:
        return
    if not title.strip():
        st.error("Enter a title first.")
        return
    alert_id = client.add_alert(
        {
            "title": title.strip(),
            "service": service,
            "severity": severity,
            "description": description.strip(),
            "starts_at": datetime.now(UTC).isoformat(),
        }
    )
    show_alert(alert_id)
    st.rerun()


def alert_page(client: ApiClient, alert_id: str, run_id: str | None = None) -> None:
    item = client.alert(alert_id)
    runs = item["investigations"]
    if runs and runs[0]["status"] == "running":
        st.header(item["id"])
        st.text(item["alert"]["title"])
        follow(client, runs[0]["id"])
        st.rerun()
    alert = item["alert"]
    st.header(item["id"])
    st.text(alert["title"])
    details, action = st.columns([3, 1], vertical_alignment="center")
    with details:
        badges(item)
        st.text(f"Service: {alert['service']}")
        st.text(f"Started: {when(alert['starts_at'])}")
        st.text(f"Source: {SOURCES[item['source']]}")
        if alert["description"]:
            st.text(alert["description"])
    with action:
        investigate_button(client, item, primary=True)
    st.divider()
    if not runs:
        st.info("This alert has not been investigated yet.")
        return
    start = next((number for number, one in enumerate(runs) if one["id"] == run_id), 0)
    run = runs[start]
    if len(runs) > 1:
        labels = [
            f"{len(runs) - number}: {STATUSES[one['status']][0]}" for number, one in enumerate(runs)
        ]
        chosen = st.selectbox(
            "Investigation (newest first)",
            range(len(runs)),
            index=start,
            format_func=lambda i: labels[i],
        )
        run = runs[chosen or 0]
    show_report(client, run)


# --- Investigation ----------------------------------------------------------------------


def follow(client: ApiClient, incident_id: str) -> None:
    with st.status("Investigating", expanded=True) as status:
        for event, data in client.follow(incident_id):
            if line := describe(event, data):
                st.text(line)
            if event == "failed":
                status.update(label="Investigation failed", state="error")
            elif event == "report":
                status.update(label="Investigation finished", state="complete")


def show_report(client: ApiClient, item: dict[str, Any]) -> None:
    report = item["report"]
    if report is None:
        st.error(item["error"] or "This investigation did not finish.")
        return
    st.subheader(OUTCOMES[report["outcome"]])
    st.text(report["summary"])
    if report["gaps"]:
        st.warning("This report is incomplete. These sources could not be checked:")
        for gap in report["gaps"]:
            st.text(f"{gap['source']}: {gap['message']}")
    evidence = {e["id"]: e["summary"] for e in report["evidence"]}
    for number, hypothesis in enumerate(report["hypotheses"], start=1):
        with st.container(border=True):
            st.markdown(
                f"**{number}. {words(hypothesis['fault_type'])} in {hypothesis['service']}**"
            )
            st.progress(hypothesis["confidence"], f"Confidence {hypothesis['confidence']:.0%}")
            st.text(hypothesis["cause"])
            st.caption("Evidence")
            for evidence_id in hypothesis["evidence_ids"]:
                st.text(f"[{evidence_id}] {evidence.get(evidence_id, '')}")
            st.caption("Suggested next step")
            st.text(hypothesis["next_step"])
    if not report["hypotheses"] and evidence:
        with st.expander("Evidence checked"):
            for evidence_id, summary in evidence.items():
                st.text(f"[{evidence_id}] {summary}")
    if report["hypotheses"]:
        fault_map(client, report["hypotheses"][0]["service"], item["alert"]["service"])
    stats = report["stats"]
    st.caption(
        f"{stats['step_count']} agent steps, {stats['tokens_used']:,} tokens, "
        f"\\${stats['cost']:.4f}, {stats['duration_s']:.0f} seconds, model {report['llm']}"
    )
    review(client, item, report["hypotheses"])


def fault_map(client: ApiClient, fault: str, alert: str) -> None:
    st.subheader("Where the fault starts")
    try:
        nodes = service_map(client)
    except RuntimeError as exc:
        st.caption(str(exc))
        return
    st.graphviz_chart(
        to_dot(nodes, fault, alert),
        width="stretch",
        alt=f"Service map. The fault starts in {fault}. The alert came from {alert}.",
    )
    st.caption("Red: the most likely cause. Yellow: services that depend on it. Arrows: needs.")


def review(client: ApiClient, item: dict[str, Any], hypotheses: list[dict[str, Any]]) -> None:
    if decision := item["review"]:
        with st.container(border=True):
            st.write("**Decision**")
            label, color = STATUSES[item["status"]]
            st.badge(label, color=color)
            st.text(f"By {decision['reviewed_by'] or 'unknown'}, {when(decision['at'])}")
            st.text(f"Reason: {decision['reason']}")
        return
    if item["status"] != "done":
        st.info(f"This report was {item['status']}.")
        return
    if not can_write():
        st.info("This report is waiting for a review.")
        return
    with st.form("review"):
        st.write("**Your review**")
        labels = [f"{words(h['fault_type'])} in {h['service']}" for h in hypotheses]
        choice = st.selectbox("Cause", range(len(labels)), format_func=lambda i: labels[i])
        reason = st.text_input("Reason")
        left, right = st.columns(2)
        accept = left.form_submit_button("Accept", disabled=not hypotheses, type="primary")
        reject = right.form_submit_button("Reject")
    if accept or reject:
        if not reason.strip():
            st.error("Enter a reason first.")
            return
        client.review(item["id"], "accept" if accept else "reject", reason, choice or 0)
        st.rerun()
