"""Web page, run with Streamlit's test tool and a fake API client."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from copilot.config import ROOT
from copilot.state import Alert, Hypothesis, Outcome, Report, RunStats, Setup
from copilot.ui.client import SignedOut, describe, parse_sse
from copilot.ui.diagram import dependents, to_dot
from copilot.ui.pages import newest_reports, top

PAGE = str(ROOT / "src" / "copilot" / "ui" / "app.py")


NODES: list[dict[str, Any]] = [
    {"name": "checkout", "kind": "service", "team": "orders", "depends_on": ["db", "payment"]},
    {"name": "db", "kind": "database", "team": None, "depends_on": []},
    {"name": "frontend", "kind": "service", "team": "web", "depends_on": ["checkout"]},
    {"name": "payment", "kind": "service", "team": "payments", "depends_on": []},
]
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
        self.runs_by_alert = {"AL-1012": [run]}
        self.reviews: list[tuple[str, str, int]] = []
        self.started: list[str] = []
        self.added: list[dict[str, Any]] = []
        self.signed_out = False
        self.searches: list[tuple[str, str]] = []
        self.events = [
            {
                "at": "2026-09-01T12:00:00Z",
                "actor": "asha",
                "action": "alert_added",
                "subject": "AL-1012",
                "detail": "High error rate",
            }
        ]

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
        return found | {"investigations": self.runs_by_alert.get(alert_id, [])}

    def add_alert(self, alert: dict[str, Any]) -> str:
        self.added.append(alert)
        self.items.insert(0, self.items[-1] | {"id": "AL-1013", "alert": alert, "source": "live"})
        return "AL-1013"

    def investigate(self, alert_id: str) -> str:
        self.started.append(alert_id)
        self.runs_by_alert[alert_id] = [self.run | {"status": "running", "report": None}]
        return "i1"

    def follow(self, incident_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
        yield "plan", {"plan": "look around"}
        for alert_id in self.started:
            self.runs_by_alert[alert_id] = [self.run]
        yield "report", self.run["report"]

    def review(self, incident_id: str, decision: str, reason: str, hypothesis: int) -> None:
        self.reviews.append((decision, reason, hypothesis))
        self.run["status"] = f"{decision}ed"
        self.run["review"] = {
            "decision": decision,
            "reason": reason,
            "reviewed_by": "asha",
            "at": "2026-09-01T13:00:00Z",
        }

    def runs(self) -> list[dict[str, Any]]:
        keys = ("id", "status", "started_by", "started_at", "review")
        report = self.run["report"]
        return [
            {key: self.run[key] for key in keys}
            | {
                "alert_id": "AL-1012",
                "title": "High error rate",
                "service": "checkout",
                "outcome": report and "root_cause_found",
                "summary": report and "Payment broke.",
                "cause_service": report and "payment",
                "fault_type": report and "bad_deployment",
                "confidence": report and 0.9,
                "cost": report and 0.005,
                "duration_s": report and 17.0,
            }
        ]

    def service_map(self) -> list[dict[str, Any]]:
        return NODES

    def knowledge(self, kind: str, query: str) -> list[dict[str, Any]]:
        self.searches.append((kind, query))
        if query == "nothing":
            return []
        return [{"source": "r1#0", "service": "all", "content": "# **Slow** memory growth"}]

    def audit(self) -> list[dict[str, Any]]:
        return self.events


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
        "started_at": "2026-09-01T12:00:00Z",
        "review": None,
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
    everything = str(page.main)
    assert DEMO["password"] not in everything
    assert "github" not in everything.lower()


def test_demo_login_with_one_click(api: FakeApi) -> None:
    page = button(open_page(api, role=None), "Use demo login").click().run()
    assert not page.exception
    assert page.header[0].value == "Dashboard"
    assert page.session_state["user"]["role"] == "demo"
    assert page.sidebar.text[0].value == "Signed in as demo"


def test_sign_in_and_out(api: FakeApi) -> None:
    page = open_page(api, role=None)
    page.text_input[0].input("asha")
    page.text_input[1].input("wrong")
    button(page, "Sign in").click().run()
    assert page.error[0].value == "Wrong username or password"
    page.text_input[1].input("right")
    button(page, "Sign in").click().run()
    assert page.header[0].value == "Dashboard"
    button(page, "Sign out").click().run()
    assert api.signed_out
    assert "Sign in" in labels(page)


def test_every_alert_can_be_investigated(api: FakeApi) -> None:
    page = open_page(api, page="alerts")
    assert labels(page).count("Investigate") + labels(page).count("Investigate again") == 10
    page.session_state["alert-page"] = 2
    page.run()
    assert labels(page).count("Investigate") == 2
    button(page, "Investigate").click().run()
    assert not page.exception
    assert api.started == ["AL-1002"]
    assert page.header[0].value == "AL-1002"
    assert page.subheader[0].value == "Root cause found"


def test_the_demo_account_sees_everything_but_changes_nothing(api: FakeApi) -> None:
    page = open_page(api, role="demo", page="alerts")
    investigate = [b for b in page.button if b.label.startswith("Investigate")]
    assert len(investigate) == 10
    assert all(b.disabled for b in investigate)
    assert "New alert" not in labels(page)
    report = open_page(api, role="demo", alert="AL-1012")
    assert report.subheader[0].value == "Root cause found"
    assert not {"Accept", "Reject"} & set(labels(report))
    assert open_page(api, role="demo", page="new").header[0].value == "Alerts"


def test_search_and_filters(api: FakeApi) -> None:
    page = open_page(api, page="alerts")
    page.text_input[0].input("al-1003").run()
    assert labels(page).count("View") == 1
    page.text_input[0].input("nothing like this").run()
    assert page.info[0].value == "No alerts match."
    page.text_input[0].input("").run()
    page.selectbox[0].select("Needs review").run()
    assert labels(page).count("View") == 1


def test_a_new_alert_opens_with_its_number(api: FakeApi) -> None:
    page = open_page(api, page="new")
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
    shown = [text.value for text in page.text]
    assert "Reason: wrong service" in shown
    assert "By asha, 01 Sep 2026, 13:00 UTC" in shown
    assert not {"Accept", "Reject"} & set(labels(page))


def test_an_inconclusive_report_shows_the_rejected_answer(api: FakeApi) -> None:
    report = api.run["report"]
    rejected = {"hypothesis": report["hypotheses"][0], "reason": "Checkout failed first."}
    report |= {"outcome": "inconclusive", "hypotheses": [], "rejected": [rejected]}
    page = open_page(api, alert="AL-1012")
    shown = [text.value for text in page.text]
    assert "Checkout failed first." in shown
    assert "<script>x</script> **bold**" in shown  # shown as plain text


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


# --- The other pages ------------------------------------------------------------------


def test_the_dashboard_adds_up(api: FakeApi) -> None:
    page = open_page(api)
    assert [m.value for m in page.metric] == ["12", "11", "1", "17 s", "$0.0050"]


def test_the_dashboard_works_before_the_first_investigation(api: FakeApi) -> None:
    api.run |= {"status": "failed", "report": None}
    assert [m.value for m in open_page(api).metric][-2:] == ["-", "-"]


@pytest.mark.parametrize("role", ["demo", "user"])
def test_the_menu_opens_every_page(api: FakeApi, role: str) -> None:
    page = open_page(api, role=role)
    names = ["Alerts", "Investigations", "Reviews", "Service map", "Knowledge", "Audit trail"]
    for name in names:
        button(page, name).click().run()
        assert not page.exception
        assert not page.error
        assert page.header[0].value == name


def test_investigations_can_be_filtered(api: FakeApi) -> None:
    page = open_page(api, page="investigations")
    row = page.dataframe[0].value.iloc[0]
    assert (row["Alert"], row["Answer"]) == ("AL-1012", "Bad deployment in payment")
    page.selectbox[0].select("Failed").run()
    assert page.info[0].value == "No investigations match."


def test_reviews_lead_to_the_report_and_keep_decisions(api: FakeApi) -> None:
    page = button(open_page(api, page="reviews"), "Review").click().run()
    assert page.header[0].value == "AL-1012"
    page.text_input[0].input("confirmed")
    button(page, "Accept").click().run()
    button(page, "Reviews").click().run()
    assert page.info[0].value == "Every report has been reviewed."
    row = page.dataframe[0].value.iloc[0]
    assert (row["Decision"], row["Reason"], row["By"]) == ("Accepted", "confirmed", "asha")


def test_the_demo_account_can_view_but_not_review(api: FakeApi) -> None:
    page = open_page(api, role="demo", page="reviews")
    assert "Review" not in labels(page)
    page = button(page, "View").click().run()
    assert page.header[0].value == "AL-1012"
    assert not {"Accept", "Reject"} & set(labels(page))


def test_an_older_investigation_opens_from_its_link(api: FakeApi) -> None:
    older = {**api.run, "id": "old", "status": "failed", "report": None, "error": "It stopped."}
    api.runs_by_alert["AL-1012"] = [api.run, older]
    assert open_page(api, alert="AL-1012", run="old").error[0].value == "It stopped."
    assert not open_page(api, alert="AL-1012").error


def test_the_service_map_explains_a_failure(api: FakeApi) -> None:
    page = open_page(api, page="services")
    page.selectbox[0].select("payment").run()
    shown = [text.value for text in page.main.text]
    assert shown == ["Affected: checkout, frontend", "Needs: nothing", "Team: payments"]


def test_a_report_still_opens_without_the_map(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> list[dict[str, Any]]:
        raise RuntimeError("The service map is not available now")

    monkeypatch.setattr(api, "service_map", missing)
    page = open_page(api, alert="AL-1012")
    assert page.subheader[0].value == "Root cause found"
    assert "The service map is not available now" in [c.value for c in page.caption]
    assert "Accept" in labels(page)


def test_knowledge_search(api: FakeApi) -> None:
    page = open_page(api, page="knowledge")
    assert "**Slow** memory growth" in [text.value for text in page.text]  # plain text
    page.text_input[0].input(" nothing ").run()
    assert page.info[0].value == "Nothing matches."
    assert api.searches == [("runbooks", ""), ("runbooks", "nothing")]


def test_the_audit_trail(api: FakeApi) -> None:
    row = open_page(api, page="audit").dataframe[0].value.iloc[0]
    assert (row["Who"], row["What"]) == ("asha", "Alert added")
    api.events = []
    assert open_page(api, page="audit").info[0].value == "Nothing has been recorded yet."


def test_small_groups_are_added_up() -> None:
    assert top(["a", "a", "b"]) == [("a", 2), ("b", 1)]
    assert top("aaabbcdef", limit=3) == [("a", 3), ("b", 2), ("Other", 4)]


def test_repeated_runs_count_once() -> None:
    runs = [
        {"id": "3", "alert_id": "AL-1", "outcome": None},
        {"id": "2", "alert_id": "AL-1", "outcome": "inconclusive"},
        {"id": "1", "alert_id": "AL-1", "outcome": "root_cause_found"},
    ]
    assert [run["id"] for run in newest_reports(runs)] == ["2"]


def test_who_depends_on_a_service() -> None:
    assert dependents(NODES, "payment") == {"checkout", "frontend"}
    assert dependents(NODES, "frontend") == set()
    circle = [{"name": "a", "depends_on": ["b"]}, {"name": "b", "depends_on": ["a"]}]
    assert dependents(circle, "a") == {"b"}


def test_the_map_marks_the_fault_and_quotes_names() -> None:
    lines = to_dot(NODES, fault="payment", alert="checkout").splitlines()
    marked = {line.split()[0]: line for line in lines if "label=" in line}
    assert "fault starts here" in marked['"payment"']
    assert "alert" in marked['"checkout"']
    assert "fault" not in marked['"db"']
    odd = [{"name": 'x"; y', "kind": "service", "team": None, "depends_on": []}]
    assert '"x\\"; y" [label=' in to_dot(odd)
