from __future__ import annotations

from datetime import UTC, datetime

import pytest

from copilot.state import Alert, FaultType, Hypothesis, TimeWindow
from copilot.tools.client import Toolbox

ALERT_AT = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Toolbox.__init__, "__defaults__", ((0, 0),))


@pytest.fixture
def alert() -> Alert:
    return Alert(title="High error rate on checkout", service="checkout", starts_at=ALERT_AT)


@pytest.fixture
def window() -> TimeWindow:
    return TimeWindow.around(ALERT_AT, 30, 5)


@pytest.fixture
def hypothesis() -> Hypothesis:
    return Hypothesis(
        service="payment",
        fault_type=FaultType.BAD_DEPLOYMENT,
        cause="payment failed right after a deployment.",
        confidence=0.9,
        evidence_ids=["metric/payment/error_rate/30", "change/c1"],
        next_step="Consider a rollback.",
    )
