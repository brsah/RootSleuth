"""Web page: sign in, choose an alert, watch the investigation, read and review the report.

The API checks what each role may do. This page only hides what a role can't use.
Text from users and models is shown with `st.text`, which never renders it as markup.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
import streamlit as st

from copilot.ui.client import ApiClient, SignedOut, describe

REPOSITORY = "https://github.com/brsah/RootSleuth"
PAGE_SIZE = 10
OUTCOMES = {
    "root_cause_found": "Root cause found",
    "no_fault_found": "No fault found",
    "inconclusive": "Inconclusive",
}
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
SOURCES = {
    "simulated": "Simulated incident",
    "recorded": "Recorded from the demo shop",
    "live": "Added by a user",
}
NEW = "new"


def words(name: str) -> str:
    return name.replace("_", " ").capitalize()


def can_write() -> bool:
    return bool(st.session_state.user["role"] == "user")


def show_alert(alert_id: str | None) -> None:
    """Open an alert, the form for a new one, or the list. The address keeps the choice."""
    st.query_params.clear()
    if alert_id:
        st.query_params["alert"] = alert_id


# --- Sign-in ------------------------------------------------------------------------


def sign_in() -> None:
    client = ApiClient(
        os.environ.get("API_URL", "http://localhost:8000"),
        visitor=st.context.headers.get("X-Forwarded-For", ""),
    )
    demo = client.demo_account()
    _, middle, _ = st.columns([1, 2, 1])
    with middle, st.container(border=True):
        st.title("RootSleuth")
        st.write("AI agents that find the root cause of incidents in a 15-service online shop.")
        used_demo = False
        if demo:
            st.caption("Public demo with simulated incidents. Read-only account:")
            st.code(f"{demo['username']} / {demo['password']}", language=None)
            used_demo = st.button("Use demo login", type="primary", width="stretch")
        with st.form("sign-in"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", width="stretch")
        st.caption(f"[Code on GitHub]({REPOSITORY})")
        if used_demo and demo:
            username, password = demo["username"], demo["password"]
        elif not submitted:
            return
        try:
            st.session_state.user = client.sign_in(username, password)
        except RuntimeError as exc:
            st.error(str(exc))
            return
        st.session_state.client = client
    st.rerun()


def sidebar(client: ApiClient) -> None:
    user = st.session_state.user
    with st.sidebar:
        st.title("RootSleuth")
        st.button("Alerts", on_click=show_alert, args=(None,), width="stretch")
        if can_write():
            st.button("New alert", on_click=show_alert, args=(NEW,), width="stretch")
        st.divider()
        st.caption("Signed in as")
        st.text(f"{user['username']} ({'read and write' if can_write() else 'read only'})")
        if st.button("Sign out", width="stretch"):
            client.sign_out()
            raise SignedOut
        st.caption(f"[Code on GitHub]({REPOSITORY})")


# --- Alerts ---------------------------------------------------------------------------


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
    st.header("Alerts")
    counts = {name: sum(a["status"] == name for a in alerts) for name in STATUSES}
    tiles: list[tuple[str, int]] = [
        ("Total", len(alerts)),
        ("Open", counts[None]),
        ("Need review", counts["done"]),
        ("Reviewed", counts["accepted"] + counts["rejected"]),
    ]
    for column, (label, value) in zip(st.columns(4), tiles, strict=True):
        column.metric(label, value, border=True)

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


def alert_page(client: ApiClient, alert_id: str) -> None:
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
        started = datetime.fromisoformat(alert["starts_at"])
        st.text(f"Service: {alert['service']}")
        st.text(f"Started: {started:%d %b %Y, %H:%M} UTC")
        st.text(f"Source: {SOURCES[item['source']]}")
        if alert["description"]:
            st.text(alert["description"])
    with action:
        investigate_button(client, item, primary=True)
    st.divider()
    if not runs:
        st.info("This alert has not been investigated yet.")
        return
    run = runs[0]
    if len(runs) > 1:
        labels = [
            f"{len(runs) - number}: {STATUSES[one['status']][0]}" for number, one in enumerate(runs)
        ]
        chosen = st.selectbox(
            "Investigation (newest first)", range(len(runs)), format_func=lambda i: labels[i]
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
    stats = report["stats"]
    st.caption(
        f"{stats['step_count']} agent steps, {stats['tokens_used']:,} tokens, "
        f"\\${stats['cost']:.4f}, {stats['duration_s']:.0f} seconds, model {report['llm']}"
    )
    review(client, item, report["hypotheses"])


def review(client: ApiClient, item: dict[str, Any], hypotheses: list[dict[str, Any]]) -> None:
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


def main() -> None:
    st.set_page_config(page_title="RootSleuth", layout="wide")
    try:
        if "user" not in st.session_state:
            sign_in()
            return
        client: ApiClient = st.session_state.client
        sidebar(client)
        alert_id = st.query_params.get("alert")
        if alert_id == NEW and can_write():
            new_alert(client)
        elif alert_id and alert_id != NEW:
            alert_page(client, alert_id)
        else:
            alert_list(client)
    except SignedOut:
        st.session_state.clear()
        st.rerun()
    except httpx.HTTPError:
        st.error("The API can't be reached. Start it with `make up`.")
    except RuntimeError as exc:
        st.error(str(exc))


main()
