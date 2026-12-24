"""Fault scripts, without Docker or a running demo."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from copilot.config import ROOT
from copilot.scenarios.format import Change, SpanRecord
from copilot.scenarios.leakage import FAILURE_SWITCHES, leaks_answer
from copilot.scenarios.loader import load_topology
from copilot.state import FaultType
from deploy.faults import inject
from deploy.faults.capture import scrub_spans
from deploy.faults.inject import Demo, record_change, start, stop
from deploy.faults.recipes import RECIPES
from deploy.faults.record import read_plan
from evals.truth import Truth


@pytest.fixture
def demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Demo, list[list[str]]]:
    folder = tmp_path / "demo"
    (folder / "src" / "flagd").mkdir(parents=True)
    variants = {"off": 0, "on": 1, "75%": 0.75, "100x": 100, "10sec": 10}
    flags = {n: {"defaultVariant": "off", "variants": variants} for n in FAILURE_SWITCHES}
    (folder / "src" / "flagd" / "demo.flagd.json").write_text(json.dumps({"flags": flags}))
    monkeypatch.setattr(inject, "CHANGES", tmp_path / "changes.json")
    commands: list[list[str]] = []

    def run(command: list[str], **options: object) -> None:
        env = options.get("env")
        assert isinstance(env, dict)
        commands.append([*command, *[v for k, v in env.items() if k.endswith("_ADDR")]])

    monkeypatch.setattr(inject.subprocess, "run", run)
    return Demo(folder), commands


def variants(demo: Demo) -> set[tuple[str, str]]:
    flags = json.loads(demo.flag_file.read_text())["flags"]
    return {(n, f["defaultVariant"]) for n, f in flags.items() if f["defaultVariant"] != "off"}


def test_recipes_are_valid() -> None:
    names = set(load_topology(ROOT / "seed").names)
    for name, recipe in RECIPES.items():
        fault = FaultType(recipe.fault_type)
        Truth(service=recipe.service, fault_type=fault, explanation=recipe.explanation)
        assert recipe.alert_service in names, name
        assert recipe.service is None or recipe.service in names, name
        assert set(recipe.flags) <= set(FAILURE_SWITCHES), name
        assert not leaks_answer(recipe.alert_title + str(recipe.change)), name
    assert {r.fault_type for r in RECIPES.values()} == {f.value for f in FaultType}


def test_a_release_sets_its_flag_restarts_and_records(
    demo: tuple[Demo, list[list[str]]],
) -> None:
    target, commands = demo
    start(target, RECIPES["payment-release"])
    assert variants(target) == {("paymentFailure", "75%")}
    assert commands[0][-1] == "payment"
    rows = json.loads(inject.CHANGES.read_text())
    change = Change.model_validate(rows[0])
    assert (change.kind, change.service) == ("deployment", "payment")
    stop(target, RECIPES["payment-release"])
    assert variants(target) == set()


def test_a_wrong_address_is_passed_and_then_undone(demo: tuple[Demo, list[list[str]]]) -> None:
    target, commands = demo
    recipe = RECIPES["checkout-payment-address"]
    start(target, recipe)
    assert commands[-1][-2:] == ["checkout", "payment-v2:50051"]
    stop(target, recipe)
    assert commands[-1][-1] == "checkout"


def test_connections_are_limited_and_freed(demo: tuple[Demo, list[list[str]]]) -> None:
    target, commands = demo
    start(target, RECIPES["database-connections"])
    assert "ALTER ROLE astronomy_user CONNECTION LIMIT 1" in commands[-1]
    stop(target, RECIPES["database-connections"])
    assert commands[-1][-1].endswith("CONNECTION LIMIT -1")


def test_stop_without_a_recipe_undoes_everything(demo: tuple[Demo, list[list[str]]]) -> None:
    target, commands = demo
    stop(target)
    recreated = {command[-1] for command in commands if "--force-recreate" in command}
    assert recreated == {"checkout", "recommendation", "shipping"}


def test_a_flag_with_a_rule_is_changed_inside_the_rule(demo: tuple[Demo, list[list[str]]]) -> None:
    target, _ = demo
    data = json.loads(target.flag_file.read_text())
    condition = {"==": [{"var": "product_id"}, "OLJCESPC7Z"]}
    data["flags"]["productCatalogFailure"]["targeting"] = {"if": [condition, "off", "off"]}
    target.flag_file.write_text(json.dumps(data))

    def rule() -> object:
        flags = json.loads(target.flag_file.read_text())["flags"]
        return flags["productCatalogFailure"]["targeting"]["if"]

    start(target, RECIPES["catalog-release"])
    assert rule() == [condition, "on", "off"]
    stop(target)
    assert rule() == [condition, "off", "off"]


def test_unknown_flags_stop_the_script(demo: tuple[Demo, list[list[str]]]) -> None:
    with pytest.raises(SystemExit, match="no flag"):
        demo[0].set_flags({"paymentFailure": "1000%"})
    with pytest.raises(SystemExit, match="not an opentelemetry-demo"):
        Demo(demo[0].folder.parent)


def test_changes_are_numbered(demo: tuple[Demo, list[list[str]]]) -> None:
    now = datetime.now(UTC)
    ids = [record_change("ad", "config", "x", now)["id"] for _ in range(2)]
    assert ids == ["c1", "c2"]


def test_a_plan_cannot_share_a_pair_between_splits(tmp_path: Path) -> None:
    path = tmp_path / "plan.csv"
    path.write_text(
        "otel-001,payment-release,dev\notel-002,nothing,holdout\notel-003,nothing,dev\n"
    )
    assert len(read_plan(path)) == 3
    path.write_text("otel-001,payment-release,dev\notel-002,payment-release,holdout\n")
    with pytest.raises(SystemExit, match="both dev and holdout"):
        read_plan(path)
    path.write_text("otel-001,unknown,dev\n")
    with pytest.raises(SystemExit, match="Bad line"):
        read_plan(path)


def test_recorded_spans_lose_flag_names_and_unknown_services() -> None:
    def span(service: str, operation: str) -> SpanRecord:
        return SpanRecord(
            trace_id=operation,
            span_id="s",
            service=service,
            operation=operation,
            start=datetime.now(UTC),
            duration_ms=1,
        )

    spans = [span("payment", "Charge"), span("payment", "flagd.Resolve"), span("grafana", "x")]
    assert [s.operation for s in scrub_spans(spans, ["payment"])] == ["Charge"]
