"""Scenario files, seed data, leakage rules and the synthetic benchmark."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from copilot.config import ROOT, Settings
from copilot.scenarios.leakage import FAILURE_SWITCHES, find_leaks, leaks_answer
from copilot.scenarios.live import fetch_logs, parse_log
from copilot.scenarios.loader import (
    ScenarioNotFound,
    find_scenario,
    list_scenarios,
    load_alert,
    load_metrics,
    load_past_incidents,
    load_runbooks,
    load_scenario,
    load_spans,
    load_topology,
)
from copilot.state import FaultType, TimeWindow
from evals.synthetic import Builder, _callers, plan
from evals.truth import Truth, load_truth

SCENARIOS = ROOT / "scenarios"
SEED = ROOT / "seed"
ALL = [(split, name) for split in ("dev", "holdout") for name in list_scenarios(SCENARIOS, split)]


@pytest.mark.parametrize("name", ["../dev/syn-001", "", "A", "syn-001/..", "missing", "a" * 80])
def test_unknown_or_unsafe_ids_are_rejected(name: str) -> None:
    with pytest.raises(ScenarioNotFound):
        find_scenario(SCENARIOS, name)


def test_unknown_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="split"):
        list_scenarios(SCENARIOS, "other")


def test_there_are_enough_scenarios() -> None:
    assert len([1 for split, _ in ALL if split == "holdout"]) >= 15
    assert len(ALL) >= 50


def test_no_scenario_leaks_its_answer() -> None:
    leaks = {name: find_leaks(find_scenario(SCENARIOS, name)) for _, name in ALL}
    assert not {name: found for name, found in leaks.items() if found}


def test_dev_and_holdout_share_no_pair_with_each_other_or_past_incidents() -> None:
    pairs: dict[str, set[tuple[str | None, str]]] = {"dev": set(), "holdout": set()}
    none = {"dev": 0, "holdout": 0}
    for split, name in ALL:
        truth = load_truth(find_scenario(SCENARIOS, name))
        if truth.fault_type == FaultType.NONE:
            none[split] += 1
        else:
            pairs[split].add((truth.service, truth.fault_type.value))
    past = {(i.service, i.fault_type) for i in load_past_incidents(SEED)}
    assert not pairs["dev"] & pairs["holdout"]
    assert not pairs["holdout"] & past
    assert sum(none.values()) >= 5
    assert min(none.values()) >= 1
    assert {fault for _, fault in pairs["dev"]} == {f.value for f in FaultType} - {"none"}


def test_a_scenario_loads_completely() -> None:
    folder = find_scenario(SCENARIOS, "syn-001")
    scenario = load_scenario(folder)
    assert scenario.id == "syn-001"
    assert len(scenario.logs) > 100
    assert scenario.changes
    assert len(load_spans(folder)) > 50
    points = load_metrics(folder)
    assert {p.metric for p in points} >= {"error_rate", "memory_mb"}
    assert points[0].ts.tzinfo is not None


def test_seed_data_is_consistent() -> None:
    topology = load_topology(SEED)
    names = set(topology.names)
    assert all(set(s.depends_on) <= names for s in topology.services)
    for runbook in load_runbooks(SEED):
        assert runbook.title and runbook.body
        assert set(runbook.services) <= names
    faults = {f.value for f in FaultType}
    for incident in load_past_incidents(SEED):
        assert incident.service in names
        assert set(incident.affected) <= names
        assert incident.fault_type in faults


@pytest.mark.parametrize("name", FAILURE_SWITCHES)
def test_every_failure_switch_is_detected(name: str) -> None:
    assert leaks_answer(f"flag {name} is on")
    assert leaks_answer(name.lower())


def test_normal_text_does_not_count_as_a_leak() -> None:
    assert not leaks_answer("Charge failed: memory limit reached, timeout from payment")


def test_find_leaks_reports_the_place(tmp_path: Path) -> None:
    for name in ("alert.json", "changes.json", "traces.jsonl"):
        (tmp_path / name).write_text("ok")
    (tmp_path / "logs.jsonl").write_text("fine\nread paymentFailure\n")
    assert find_leaks(tmp_path) == ["logs.jsonl:2: paymentFailure"]
    (tmp_path / "alert.json").unlink()
    assert "alert.json: file is missing" in find_leaks(tmp_path)


def test_truth_requires_a_service_only_for_faults() -> None:
    Truth(service=None, fault_type=FaultType.NONE, explanation="")
    with pytest.raises(ValueError, match="null"):
        Truth(service=None, fault_type=FaultType.MEMORY_LEAK, explanation="")
    with pytest.raises(ValueError, match="null"):
        Truth(service="ad", fault_type=FaultType.NONE, explanation="")


def test_generator_plan_is_stable_and_skips_used_pairs() -> None:
    topology = load_topology(SEED)
    used = {("ad", "memory_leak")}
    first = plan(topology, used)
    assert first == plan(topology, used)
    assert ("ad", FaultType.MEMORY_LEAK) not in {(s, f) for s, f, _ in first}
    assert len(first) == 50


def test_generator_is_repeatable(tmp_path: Path) -> None:
    topology = load_topology(SEED)
    for name in ("a", "b"):
        rng = random.Random(1)
        Builder(rng, topology, "payment", FaultType.MISCONFIGURATION).write(tmp_path / name)
    for file in ("logs.jsonl", "traces.jsonl", "changes.json", "alert.json"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()
    alert = load_alert(tmp_path / "a")
    assert alert.service in {"payment", *_callers(topology, "payment")}


# --- Live logs ----------------------------------------------------------------


def log_row(**changes: object) -> dict[str, object]:
    row: dict[str, object] = {
        "body": "Charge failed",
        "observedTimestamp": "2026-09-01T11:59:00.123456789Z",
        "severity": {"text": "Error"},
        "resource": {"service.name": "payment"},
        "traceId": "abc",
    }
    return {**row, **changes}


def test_parse_log_reads_nested_and_dotted_fields() -> None:
    line = parse_log(log_row())
    assert line is not None
    assert (line.service, line.level, line.trace_id) == ("payment", "ERROR", "abc")
    assert line.ts == datetime(2026, 9, 1, 11, 59, 0, 123456, tzinfo=UTC)
    deep = parse_log(log_row(resource={"service": {"name": "cart"}}, traceId=""))
    assert deep is not None
    assert (deep.service, deep.trace_id) == ("cart", None)
    flat = parse_log({**log_row(resource=None), "resource.service.name": "ad"})
    assert flat is not None
    assert flat.service == "ad"


def test_parse_log_skips_incomplete_rows() -> None:
    assert parse_log(log_row(body="")) is None
    assert parse_log(log_row(resource={})) is None


def test_fetch_logs_filters_unknown_services_and_leaks(window: TimeWindow) -> None:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        rows = [
            log_row(),
            log_row(resource={"service.name": "grafana"}),
            log_row(body="flag paymentFailure is on"),
        ]
        hits = [{"_source": row} for row in rows] if len(requests) == 1 else []
        return httpx.Response(200, json={"hits": {"hits": hits}})

    client = httpx.Client(transport=httpx.MockTransport(handle), base_url="http://test")
    lines = fetch_logs(Settings(), ["payment"], window, client)
    assert [line.body for line in lines] == ["Charge failed"]
    period = requests[0]["query"]["function_score"]["query"]["bool"]["filter"][0]["range"]
    assert period["observedTimestamp"]["gte"] == window.baseline_start.isoformat()
    assert len(requests) == 2
    for request in requests:
        score = request["query"]["function_score"]
        assert score["boost_mode"] == "replace"
        assert {"terms": {"resource.service.name.keyword": ["payment"]}} in score["query"]["bool"][
            "filter"
        ]
