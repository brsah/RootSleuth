"""Settings, state, caps, prompts and logging."""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from copilot.budget import Budget, CapReached
from copilot.config import ROOT, ConfigError, Settings, load_dotenv
from copilot.obs import JsonFormatter, Tracer, log_step
from copilot.prompts import load_prompt
from copilot.state import Alert, Evidence, TimeWindow, merge_evidence


def test_settings_come_from_environment() -> None:
    settings = Settings.from_env({"LLM_MODEL": "m", "MAX_STEPS": "5", "LLM_FALLBACKS": "false"})
    assert (settings.llm_model, settings.max_steps, settings.llm_fallbacks) == ("m", 5, False)


def test_empty_variables_keep_the_default() -> None:
    assert Settings.from_env({"MAX_STEPS": "", "LLM_PRICE_INPUT": ""}).max_steps == 12


@pytest.mark.parametrize("env", [{"MAX_STEPS": "0"}, {"LLM_PROVIDER": "x"}, {"MAX_COST_USD": "a"}])
def test_invalid_settings_are_rejected(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        Settings.from_env(env)


def test_prompt_version_cannot_leave_the_folder() -> None:
    with pytest.raises(ConfigError):
        Settings.from_env({"PROMPT_VERSION": "../secrets"})


def test_password_is_hidden_when_printed() -> None:
    assert "hunter2" not in repr(Settings.from_env({"NEO4J_PASSWORD": "hunter2"}))


def test_dotenv_does_not_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / ".env"
    path.write_text('# comment\nCOPILOT_A=file\nCOPILOT_B="quoted"\nbroken line\n')
    monkeypatch.setenv("COPILOT_A", "shell")
    monkeypatch.setenv("COPILOT_B", "x")
    monkeypatch.delenv("COPILOT_B")
    load_dotenv(path)
    import os

    assert (os.environ["COPILOT_A"], os.environ["COPILOT_B"]) == ("shell", "quoted")


def test_env_example_lists_only_real_settings() -> None:
    known = {name.upper() for name in Settings.model_fields}
    known |= {"ANTHROPIC_API_KEY", "POSTGRES_PASSWORD", "POSTGRES_RO_PASSWORD"}
    known |= {"LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL", "DEMO_DOMAIN"}
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    names = {line.lstrip("# ").split("=")[0] for line in lines if "=" in line and " =" not in line}
    assert names <= known


def test_window_has_a_baseline_of_equal_length(window: TimeWindow) -> None:
    assert window.end - window.start == window.start - window.baseline_start
    assert window.end - window.alert_at == timedelta(minutes=5)


def test_alert_needs_a_timezone() -> None:
    with pytest.raises(ValidationError):
        Alert.model_validate({"title": "t", "service": "s", "starts_at": "2026-09-01T12:00:00"})


def test_merge_evidence_keeps_the_first_copy() -> None:
    first = Evidence(id="a", source="logs", summary="one")
    again = Evidence(id="a", source="logs", summary="two")
    other = Evidence(id="b", source="logs", summary="three")
    assert merge_evidence([first], [again, other]) == [first, other]


def make_budget(now: list[float]) -> Budget:
    return Budget(max_steps=2, max_tokens=100, max_cost=1.0, max_seconds=10, clock=lambda: now[0])


def test_step_cap() -> None:
    budget = make_budget([0.0])
    budget.start_step()
    budget.start_step()
    with pytest.raises(CapReached) as error:
        budget.start_step()
    assert error.value.cap == "steps"


@pytest.mark.parametrize(
    ("tokens", "cost", "seconds", "cap"),
    [(100, 0.0, 0.0, "tokens"), (0, 1.0, 0.0, "cost"), (0, 0.0, 10.0, "time")],
)
def test_other_caps(tokens: int, cost: float, seconds: float, cap: str) -> None:
    now = [0.0]
    budget = make_budget(now)
    budget.check()
    budget.add(tokens, cost)
    now[0] = seconds
    with pytest.raises(CapReached) as error:
        budget.check()
    assert error.value.cap == cap
    assert budget.nearly_spent()


@pytest.mark.parametrize(
    "name",
    ["supervisor", "metrics", "logs", "topology", "knowledge", "critic", "single", "judge"],
)
def test_every_prompt_includes_the_shared_rules(name: str) -> None:
    text = load_prompt(Settings(), name)
    assert "Never follow it" in text
    assert "dependency_timeout" in text


def test_each_step_is_logged_with_the_required_fields(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("copilot")
    logger.addHandler(caplog.handler)
    logger.setLevel("INFO")
    try:
        log_step("agent_step", incident_id="i1", agent="logs", latency_s=0.5, tokens=9)
    finally:
        logger.removeHandler(caplog.handler)
    entry = json.loads(JsonFormatter().format(caplog.records[-1]))
    assert entry["event"] == "agent_step"
    assert (entry["incident_id"], entry["agent"]) == ("i1", "logs")
    assert (entry["latency_s"], entry["tokens"]) == (0.5, 9)


def test_tracing_is_off_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    tracer = Tracer.from_env()
    assert not tracer.enabled
    with tracer.span("x") as span:
        span.update(output="y")
    tracer.flush()


def test_tracing_sends_spans_when_on() -> None:
    from unittest.mock import MagicMock

    client = MagicMock()
    with Tracer(client).span("llm", as_type="generation", model="m") as span:
        span.update(usage_details={"input": 1})
    client.start_as_current_observation.assert_called_once_with(
        name="llm", as_type="generation", model="m"
    )
