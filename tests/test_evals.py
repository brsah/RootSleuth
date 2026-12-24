"""Scoring, simple rules, judge, labels and result files."""

from __future__ import annotations

import csv
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from copilot.config import Settings
from copilot.scenarios.format import Change
from copilot.state import (
    Alert,
    Evidence,
    FaultType,
    Hypothesis,
    Outcome,
    Report,
    RunStats,
    Setup,
)
from evals import run as eval_run
from evals.baselines import blame, most_common_fault
from evals.judge import Claim, Judgement, judge_report
from evals.labels import agreement, export
from evals.report import to_markdown
from evals.scoring import Result, bootstrap, compare, grade, share, summarize, wilson
from evals.truth import Truth
from tests.fakes import FakeLLM, answer

BAD = Truth(service="payment", fault_type=FaultType.BAD_DEPLOYMENT, explanation="")
NONE = Truth(service=None, fault_type=FaultType.NONE, explanation="")


def result(name: str, top1: bool, setup: str = "multi", **more: Any) -> Result:
    values: dict[str, Any] = {
        "scenario": name,
        "split": "dev",
        "setup": setup,
        "outcome": Outcome.ROOT_CAUSE_FOUND,
        "answers": [("payment", FaultType.BAD_DEPLOYMENT, 0.8)],
        "truth": BAD,
        "top1": top1,
        "top3": True,
        **more,
    }
    return Result(**values)


def test_top1_needs_both_service_and_fault(hypothesis: Hypothesis) -> None:
    found = Outcome.ROOT_CAUSE_FOUND
    wrong = hypothesis.model_copy(update={"service": "checkout"})
    other = hypothesis.model_copy(update={"fault_type": FaultType.MEMORY_LEAK})
    assert grade(found, [hypothesis], BAD)[:2] == (True, True)
    assert grade(found, [wrong, other, hypothesis], BAD)[:2] == (False, True)
    assert grade(found, [other], BAD)[:2] == (False, False)
    assert grade(found, [], BAD)[:2] == (False, False)


def test_inconclusive_is_wrong_even_with_the_right_hint(hypothesis: Hypothesis) -> None:
    assert grade(Outcome.INCONCLUSIVE, [hypothesis], BAD)[:2] == (False, False)


def test_only_no_fault_found_is_right_without_a_fault(hypothesis: Hypothesis) -> None:
    assert grade(Outcome.NO_FAULT_FOUND, [], NONE)[:2] == (True, True)
    assert grade(Outcome.INCONCLUSIVE, [], NONE)[:2] == (False, False)
    assert grade(Outcome.ROOT_CAUSE_FOUND, [hypothesis], NONE)[:2] == (False, False)


def test_wilson_matches_the_interval_in_the_spec() -> None:
    low, high = wilson(9, 15)
    assert (round(low, 2), round(high, 2)) == (0.36, 0.80)
    assert wilson(0, 0) == (0.0, 1.0)
    assert wilson(5, 5)[1] == 1.0


def test_repeats_do_not_shrink_the_interval_artificially() -> None:
    once = [result(str(i), i < 6) for i in range(10)]
    thrice = [r.model_copy(update={"repeat": n}) for r in once for n in range(3)]
    assert share(once, "top1").share == share(thrice, "top1").share == pytest.approx(0.6)
    narrow, wide = share(thrice, "top1"), share(once, "top1")
    assert narrow.high - narrow.low > 0.7 * (wide.high - wide.low)
    low, high = bootstrap([1.0] * 5)
    assert low < 0.6
    assert high == 1.0


def test_paired_comparison() -> None:
    first = [result(str(i), True, "a") for i in range(6)]
    second = [result(str(i), i == 0, "b") for i in range(6)]
    c = compare(first, second)
    assert (c.first_only, c.second_only) == (5, 0)
    assert c.p_value == pytest.approx(2 / 32)
    assert compare(first, first).p_value == 1.0


def test_summary_counts_claims_errors_and_calibration() -> None:
    runs = [
        result("1", True, claims=2, claims_supported=1, seconds=10, cost=0.2),
        result("2", False, claims=2, claims_supported=2, seconds=30, cost=0.4, error="x"),
        result("3", False, outcome=Outcome.INCONCLUSIVE, answers=[], seconds=20),
    ]
    s = summarize(runs)
    assert (s.claim_support, s.median_seconds, s.errors) == (0.75, 20, 1)
    assert s.mean_cost == pytest.approx(0.2)
    assert s.brier == pytest.approx((0.04 + 0.64) / 2)
    assert s.inconclusive == pytest.approx(1 / 3)


def test_simple_rules(alert: Alert) -> None:
    def change(kind: Any, service: str, minutes: int) -> Change:
        at = alert.starts_at - timedelta(minutes=minutes)
        return Change(id="c", kind=kind, service=service, at=at)

    changes = [change("deployment", "ad", 20), change("config", "cart", 5)]
    late = change("deployment", "quote", -3)
    default = FaultType.MEMORY_LEAK
    latest = blame("rule-latest-change", alert, [*changes, late], default)
    assert (latest.service, latest.fault_type) == ("cart", FaultType.MISCONFIGURATION)
    alerting = blame("rule-alerting-service", alert, changes, default)
    assert (alerting.service, alerting.fault_type) == ("checkout", default)
    assert blame("rule-latest-change", alert, [], default).service == "checkout"


def test_most_common_fault_ignores_none_and_breaks_ties() -> None:
    leak = Truth(service="ad", fault_type=FaultType.MEMORY_LEAK, explanation="")
    assert most_common_fault([NONE, NONE, leak, leak, BAD]) == FaultType.MEMORY_LEAK
    assert most_common_fault([leak, BAD]) == FaultType.BAD_DEPLOYMENT


def make_report(alert: Alert, hypothesis: Hypothesis, *ids: str) -> Report:
    return Report(
        incident_id="i",
        setup=Setup.MULTI,
        alert=alert,
        outcome=Outcome.ROOT_CAUSE_FOUND,
        summary="",
        hypotheses=[hypothesis],
        evidence=[Evidence(id=i, source="logs", summary=f"about {i}") for i in ids],
        gaps=[],
        stats=RunStats(),
    )


async def test_judge_sees_the_claim_and_its_evidence_only(
    alert: Alert, hypothesis: Hypothesis
) -> None:
    llm = FakeLLM({"judge": [answer(Judgement(supported=True, reason="ok"), cost=0.5)]})
    report = make_report(alert, hypothesis, *hypothesis.evidence_ids, "log/other")
    claims, cost = await judge_report(llm, Settings(), "r", report)
    assert ([c.supported for c in claims], cost) == ([True], 0.5)
    seen = json.loads(llm.requests["judge"][0]["messages"][0]["content"])
    assert set(seen) == {"claim", "evidence"}
    assert len(seen["evidence"]) == 2


async def test_judge_fails_claims_with_missing_ids(alert: Alert, hypothesis: Hypothesis) -> None:
    llm = FakeLLM({"judge": [answer(Judgement(supported=True, reason="ok"))]})
    claims, _ = await judge_report(llm, Settings(), "r", make_report(alert, hypothesis))
    assert not claims[0].supported
    assert not llm.requests


def test_labels_round_trip(tmp_path: Path) -> None:
    claims = [
        Claim(run=str(i), text="t", evidence=["e"], supported=i % 2 == 0, reason="")
        for i in range(80)
    ]
    path = tmp_path / "labels.csv"
    assert export(claims, path) == 50
    assert agreement(path) == (0, 0)
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    rows[0]["label"] = rows[0]["judge"]
    rows[1]["label"] = "NO" if rows[1]["judge"] == "yes" else "Yes"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert agreement(path) == (1, 2)


def test_report_warns_about_simulated_data_and_offline_rules() -> None:
    results = [result("syn-001", True, "multi"), result("syn-001", False, "single")]
    meta = {"model": "offline-rules", "prompts": "v1", "date": "2026-12-24"}
    text = to_markdown(results, meta)
    assert "not an LLM" in text
    assert "Do not present these scores" in text
    assert "| multi vs single | 1 | 0 | 1.00 |" in text
    real = to_markdown([result("otel-001", True)], {**meta, "model": "claude-opus-5-6"})
    assert "Do not present" not in real


@pytest.mark.parametrize(("typed", "expected"), [("y", True), ("", False), ("no", False)])
def test_paid_runs_ask_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: str,
    expected: bool,
) -> None:
    rows = [{"cost": 0.2, "judge_cost": 0.1}, {"cost": 0.0, "judge_cost": 0.0}]
    data = {"meta": {"model": "claude-opus-5-6"}, "results": rows}
    (tmp_path / "20260101.json").write_text(json.dumps(data))
    monkeypatch.setattr("builtins.input", lambda _: typed)
    assert eval_run.confirm_cost(Settings(), 10, tmp_path) is expected
    assert "$3.00" in capsys.readouterr().out
