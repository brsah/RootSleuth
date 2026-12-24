"""Web page, run with Streamlit's test tool and a fake API client."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from copilot.config import ROOT
from copilot.state import Alert, Hypothesis, Outcome, Report, RunStats, Setup
from copilot.ui.client import describe, parse_sse

PAGE = str(ROOT / "src" / "copilot" / "ui" / "app.py")


class FakeApi:
    def __init__(self, item: dict[str, Any]) -> None:
        self.item = item
        self.reviews: list[tuple[str, str, int]] = []
        self.status = {"enabled": False, "left": 0}

    def demo(self) -> dict[str, Any]:
        return self.status

    def scenarios(self) -> list[str]:
        return ["syn-001"]

    def recent(self) -> list[dict[str, Any]]:
        return [self.item]

    def start(self, body: dict[str, Any]) -> str:
        self.started = body
        return "i1"

    def get(self, incident_id: str) -> dict[str, Any]:
        return self.item

    def follow(self, incident_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
        yield "plan", {"plan": "look around"}
        yield "report", self.item["report"]

    def review(self, incident_id: str, decision: str, reason: str, hypothesis: int) -> None:
        self.reviews.append((decision, reason, hypothesis))
        self.item["status"] = f"{decision}ed"


@pytest.fixture
def api(alert: Alert, hypothesis: Hypothesis, monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    report = Report(
        incident_id="i1",
        setup=Setup.MULTI,
        alert=alert,
        outcome=Outcome.ROOT_CAUSE_FOUND,
        summary="Payment broke.",
        hypotheses=[hypothesis.model_copy(update={"cause": "<script>x</script> **bold**"})],
        evidence=[],
        gaps=[],
        stats=RunStats(),
    )
    item = {
        "id": "i1",
        "status": "done",
        "alert": alert.model_dump(mode="json"),
        "report": report.model_dump(mode="json"),
        "error": None,
    }
    fake = FakeApi(item)
    monkeypatch.setattr("copilot.ui.client.ApiClient", lambda url: fake)
    import streamlit as st

    st.cache_resource.clear()
    return fake


def open_page(**query: str) -> AppTest:
    page = AppTest.from_file(PAGE, default_timeout=30)
    for name, value in query.items():
        page.query_params[name] = value
    return page.run()


def test_start_an_investigation(api: FakeApi) -> None:
    page = open_page()
    assert not page.exception
    next(b for b in page.button if "nvestigat" in b.label).click().run()
    assert not page.exception
    assert api.started == {"scenario": "syn-001"}
    assert "i1" in page.query_params["incident"]
    assert page.subheader[0].value == "Root cause found"


def test_report_and_review(api: FakeApi) -> None:
    page = open_page(incident="i1")
    assert not page.exception
    assert page.header[0].value == "High error rate on checkout"
    # Model output is shown as plain text, so it can't add markup to the page.
    assert "<script>x</script> **bold**" in [text.value for text in page.text]
    reject = next(b for b in page.button if b.label == "Reject")
    reject.click().run()
    assert page.error[0].value == "Enter a reason first."
    page.text_input[0].input("wrong service")
    next(b for b in page.button if b.label == "Reject").click().run()
    assert api.reviews == [("reject", "wrong service", 0)]
    assert "rejected" in page.info[0].value


def test_public_demo_offers_only_saved_scenarios(api: FakeApi) -> None:
    api.status = {"enabled": True, "left": 3}
    page = open_page()
    assert not page.exception
    assert "simulated" in page.info[0].value
    assert "3 investigations left" in page.info[0].value
    assert not page.radio
    assert not page.text_input
    next(b for b in page.button if b.label == "Investigate").click().run()
    assert api.started == {"scenario": "syn-001"}
    report = open_page(incident="i1")
    assert report.subheader[0].value == "Root cause found"
    assert not {"Accept", "Reject"} & {b.label for b in report.button}


def test_public_demo_without_runs_left(api: FakeApi) -> None:
    api.status = {"enabled": True, "left": 0}
    assert next(b for b in open_page().button if b.label == "Investigate").disabled


def test_failed_investigation_shows_the_error(api: FakeApi) -> None:
    api.item |= {"status": "failed", "report": None, "error": "It stopped."}
    assert open_page(incident="i1").error[0].value == "It stopped."


def test_parse_sse() -> None:
    lines = ["event: a", 'data: {"x": 1}', "", ": comment", "event: b", "data: {}", "", "data: {}"]
    assert list(parse_sse(lines)) == [("a", {"x": 1}), ("b", {})]


@pytest.mark.parametrize(
    ("event", "data", "text"),
    [
        ("plan", {"plan": "p"}, "Supervisor: p"),
        ("agent_started", {"agent": "logs", "step": 2}, "Step 2: logs agent started"),
        ("gap", {"message": "m"}, "Could not check: m"),
        ("agent_finished", {}, None),
    ],
)
def test_describe(event: str, data: dict[str, Any], text: str | None) -> None:
    assert describe(event, data) == text
