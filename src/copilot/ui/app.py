"""Web page: start an investigation, watch it live, read the report, accept or reject it."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import httpx
import streamlit as st

from copilot.ui.client import ApiClient, describe

OUTCOMES = {
    "root_cause_found": "Root cause found",
    "no_fault_found": "No fault found",
    "inconclusive": "Inconclusive",
}
REPOSITORY = "https://github.com/brsah/RootSleuth"


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient(os.environ.get("API_URL", "http://localhost:8000"))


def words(name: str) -> str:
    return name.replace("_", " ").capitalize()


def introduce(left: int) -> None:
    st.write(
        "An alert fires in an online shop with 15 services. A team of AI agents checks its "
        "metrics, logs, traces, dependencies and recent changes, then names the most likely "
        "cause with evidence."
    )
    st.info(
        f"Public demo with simulated incidents. {left} investigations left today. "
        f"[Code on GitHub]({REPOSITORY})"
    )


def new_incident(client: ApiClient, demo: dict[str, Any]) -> None:
    if demo["enabled"]:
        introduce(demo["left"])
        source = "Saved scenario"
    else:
        source = st.radio("Source", ["Saved scenario", "Live alert"], horizontal=True)
    with st.form("new"):
        if source == "Saved scenario":
            scenario = st.selectbox("Scenario", client.scenarios())
            body: dict[str, Any] = {"scenario": scenario}
        else:
            title = st.text_input("Alert title", "High error rate on checkout")
            service = st.text_input("Service", "checkout")
            description = st.text_area("Description")
            body = {
                "alert": {
                    "title": title,
                    "service": service,
                    "description": description,
                    "starts_at": datetime.now(UTC).isoformat(),
                }
            }
        started = st.form_submit_button(
            "Investigate", type="primary", disabled=demo["enabled"] and not demo["left"]
        )
    if started:
        incident_id = client.start(body)
        follow(client, incident_id)
        st.query_params["incident"] = incident_id
        st.rerun()


def follow(client: ApiClient, incident_id: str) -> None:
    with st.status("Investigating", expanded=True) as status:
        for event, data in client.follow(incident_id):
            if line := describe(event, data):
                st.text(line)
            if event == "failed":
                status.update(label="Investigation failed", state="error")
            elif event == "report":
                status.update(label="Investigation finished", state="complete")


def show_report(client: ApiClient, incident_id: str, demo: dict[str, Any]) -> None:
    item = client.get(incident_id)
    if item["status"] == "running":
        follow(client, incident_id)
        item = client.get(incident_id)
    st.header(item["alert"]["title"])
    report = item["report"]
    if report is None:
        st.error(item["error"] or "This investigation did not finish.")
        return
    st.subheader(OUTCOMES[report["outcome"]])
    st.write(report["summary"])
    if report["gaps"]:
        lines = "\n".join(f"- {gap['source']}: {gap['message']}" for gap in report["gaps"])
        st.warning(f"This report is incomplete.\n{lines}")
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
        f"${stats['cost']:.4f}, {stats['duration_s']:.0f} seconds, model {report['llm']}"
    )
    if not demo["enabled"]:
        review(client, item, report["hypotheses"])


def review(client: ApiClient, item: dict[str, Any], hypotheses: list[dict[str, Any]]) -> None:
    if item["status"] != "done":
        st.info(f"This report was {item['status']}.")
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
    st.set_page_config(page_title="RootSleuth", layout="centered")
    st.title("RootSleuth")
    client = get_client()
    try:
        demo = client.demo()
        with st.sidebar:
            if st.button("New investigation", use_container_width=True):
                st.query_params.clear()
                st.rerun()
            st.caption("Recent")
            for item in client.recent():
                if st.button(item["alert"]["title"], key=item["id"], help=item["status"]):
                    st.query_params["incident"] = item["id"]
                    st.rerun()
        if incident_id := st.query_params.get("incident"):
            show_report(client, incident_id, demo)
        else:
            new_incident(client, demo)
    except httpx.TransportError:
        st.error("The API can't be reached. Start it with `make up`.")
    except RuntimeError as exc:
        st.error(str(exc))


main()
