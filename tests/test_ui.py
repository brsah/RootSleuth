"""Web page, run with Streamlit's test tool and a fake API client."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from copilot.config import ROOT
from copilot.state import Alert, Hypothesis, Outcome, Report, RunStats, Setup
from copilot.ui.client import SignedOut, describe, parse_sse

PAGE = str(ROOT / "src" / "copilot" / "ui" / "app.py")


DEMO = {"username": "demo", "password": "public-demo-password"}


class FakeApi:
    def __init__(self, alert: dict[str, Any], run: dict[str, Any]) -> None:
        self.run = run
        self.items = [
            {"id": f"AL-{1000 + n}", "alert": alert, "source": "simulated", "created_by": None}
            | {"status": None, "summary": None}
            for n in range(12, 0, -1)
        ]
        self.items[0] |= {"status": "done", "summary": "Payment broke."}
        self.runs = {"AL-1012": [run]}
        self.reviews: list[tuple[str, str, int]] = []
        self.started: list[str] = []
        self.added: list[dict[str, Any]] = []
        self.signed_out = False

    def demo_account(self) -> dict[str, str] | None:
        return DEMO

    def sign_in(self, username: str, password: str) -> dict[str, str]:
        if {"username": username, "password": password} == DEMO:
            return {"username": "demo", "role": "demo"}
        if (username, password) == ("asha", "right"):
            return {"username": "asha", "role": "user"}
        raise RuntimeError("Wrong username or password")

    def sign_out(self) -> None:
        self.signed_out = True

    def services(self) -> list[str]:
        return ["checkout", "payment"]

    def alerts(self) -> list[dict[str, Any]]:
        return self.items

    def alert(self, alert_id: str) -> dict[str, Any]:
        found = next((item for item in self.items if item["id"] == alert_id), None)
        if found is None:
            raise RuntimeError("No such alert")
        return found | {"investigations": self.runs.get(alert_id, [])}

    def add_alert(self, alert: dict[str, Any]) -> str:
        self.added.append(alert)
        self.items.insert(0, self.items[-1] | {"id": "AL-1013", "alert": alert, "source": "live"})
        return "AL-1013"

    def investigate(self, alert_id: str) -> str:
        self.started.append(alert_id)
        self.runs[alert_id] = [self.run | {"status": "running", "report": None}]
        return "i1"

    def follow(self, incident_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
        yield "plan", {"plan": "look around"}
        for alert_id in self.started:
            self.runs[alert_id] = [self.run]
        yield "report", self.run["report"]

    def review(self, incident_id: str, decision: str, reason: str, hypothesis: int) -> None:
        self.reviews.append((decision, reason, hypothesis))
        self.run["status"] = f"{decision}ed"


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
    run = {
        "id": "i1",
        "status": "done",
        "alert": alert.model_dump(mode="json"),
        "report": report.model_dump(mode="json"),
        "error": None,
        "started_by": "asha",
    }
    fake = FakeApi(alert.model_dump(mode="json"), run)
    monkeypatch.setattr("copilot.ui.client.ApiClient", lambda *args, **kwargs: fake)
    return fake


def open_page(api: FakeApi, role: str | None = "user", **query: str) -> AppTest:
    page = AppTest.from_file(PAGE, default_timeout=30)
    if role:
        page.session_state["user"] = {"username": "asha", "role": role}
        page.session_state["client"] = api
    for name, value in query.items():
        page.query_params[name] = value
    page.run()
    assert not page.exception
    return page


def button(page: AppTest, label: str) -> Any:
    return next(b for b in page.button if b.label == label)


def labels(page: AppTest) -> list[str]:
    return [b.label for b in page.button]


def test_nothing_is_shown_before_the_sign_in(api: FakeApi) -> None:
    page = open_page(api, role=None, alert="AL-1012")
    assert labels(page) == ["Use demo login", "Sign in"]
    assert "Payment broke." not in [text.value for text in page.text]
    assert page.code[0].value == "demo / public-demo-password"


def test_demo_login_with_one_click(api: FakeApi) -> None:
    page = button(open_page(api, role=None), "Use demo login").click().run()
    assert not page.exception
    assert page.header[0].value == "Alerts"
    assert page.session_state["user"]["role"] == "demo"


def test_sign_in_and_out(api: FakeApi) -> None:
    page = open_page(api, role=None)
    page.text_input[0].input("asha")
    page.text_input[1].input("wrong")
    button(page, "Sign in").click().run()
    assert page.error[0].value == "Wrong username or password"
    page.text_input[1].input("right")
    button(page, "Sign in").click().run()
    assert page.header[0].value == "Alerts"
    button(page, "Sign out").click().run()
    assert api.signed_out
    assert "Sign in" in labels(page)


def test_every_alert_can_be_investigated(api: FakeApi) -> None:
    page = open_page(api)
    assert [m.value for m in page.metric] == ["12", "11", "1", "0"]
    assert labels(page).count("Investigate") + labels(page).count("Investigate again") == 10
    page.number_input[0].set_value(2).run()
    assert labels(page).count("Investigate") == 2
    button(page, "Investigate").click().run()
    assert not page.exception
    assert api.started == ["AL-1002"]
    assert page.header[0].value == "AL-1002"
    assert page.subheader[0].value == "Root cause found"


def test_the_demo_account_sees_everything_but_changes_nothing(api: FakeApi) -> None:
    page = open_page(api, role="demo")
    investigate = [b for b in page.button if b.label.startswith("Investigate")]
    assert len(investigate) == 10
    assert all(b.disabled for b in investigate)
    assert "New alert" not in labels(page)
    report = open_page(api, role="demo", alert="AL-1012")
    assert report.subheader[0].value == "Root cause found"
    assert not {"Accept", "Reject"} & set(labels(report))
    assert open_page(api, role="demo", alert="new").header[0].value == "Alerts"


def test_search_and_filters(api: FakeApi) -> None:
    page = open_page(api)
    page.text_input[0].input("al-1003").run()
    assert labels(page).count("View") == 1
    page.text_input[0].input("nothing like this").run()
    assert page.info[0].value == "No alerts match."
    page.text_input[0].input("").run()
    page.selectbox[0].select("Needs review").run()
    assert labels(page).count("View") == 1


def test_a_new_alert_opens_with_its_number(api: FakeApi) -> None:
    page = open_page(api, alert="new")
    button(page, "Save alert").click().run()
    assert page.error[0].value == "Enter a title first."
    page.text_input[0].input("Slow **checkout**")
    button(page, "Save alert").click().run()
    assert not page.exception
    assert (api.added[0]["title"], api.added[0]["service"]) == ("Slow **checkout**", "checkout")
    assert page.header[0].value == "AL-1013"
    assert "Slow **checkout**" in [text.value for text in page.text]  # not rendered as markup
    assert button(page, "Investigate")


def test_report_and_review(api: FakeApi) -> None:
    page = open_page(api, alert="AL-1012")
    # Model output is shown as plain text, so it can't add markup to the page.
    assert "<script>x</script> **bold**" in [text.value for text in page.text]
    button(page, "Reject").click().run()
    assert page.error[0].value == "Enter a reason first."
    page.text_input[0].input("wrong service")
    button(page, "Reject").click().run()
    assert api.reviews == [("reject", "wrong service", 0)]
    assert "rejected" in page.info[0].value


def test_failed_investigation_shows_the_error(api: FakeApi) -> None:
    api.run |= {"status": "failed", "report": None, "error": "It stopped."}
    assert open_page(api, alert="AL-1012").error[0].value == "It stopped."


def test_an_unknown_alert_is_explained(api: FakeApi) -> None:
    assert open_page(api, alert="AL-9").error[0].value == "No such alert"


def test_an_ended_session_leads_to_the_sign_in(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ended() -> list[dict[str, Any]]:
        raise SignedOut

    monkeypatch.setattr(api, "alerts", ended)
    assert "Sign in" in labels(open_page(api))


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
