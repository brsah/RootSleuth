"""Audit trail: who signed in or changed something, and when.

It never stores IP addresses. Each event is saved together with its change, so neither can
exist without the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from copilot.vector.models import AuditRow

Action = Literal[
    "signed_in",
    "signed_out",
    "sign_in_failed",
    "account_saved",
    "alert_added",
    "investigation_started",
    "investigation_finished",
    "investigation_failed",
    "report_accepted",
    "report_rejected",
]
# Hidden from the public demo account
ACCOUNT_ACTIONS: tuple[Action, ...] = (
    "signed_in",
    "signed_out",
    "sign_in_failed",
    "account_saved",
)
SYSTEM = "system"
MAX_EVENTS = 500


@dataclass(frozen=True)
class AuditEvent:
    at: datetime
    actor: str
    action: Action
    subject: str | None
    detail: str | None


def record(
    session: Session,
    actor: str,
    action: Action,
    subject: str | None = None,
    detail: str | None = None,
) -> None:
    session.add(
        AuditRow(ts=datetime.now(UTC), actor=actor, action=action, subject=subject, detail=detail)
    )


def read(engine: Engine, *, include_accounts: bool) -> list[AuditEvent]:
    """Newest first."""
    query = select(AuditRow).order_by(AuditRow.id.desc()).limit(MAX_EVENTS)
    if not include_accounts:
        query = query.where(AuditRow.action.not_in(ACCOUNT_ACTIONS))
    with Session(engine) as session:
        return [
            AuditEvent(row.ts, row.actor, row.action, row.subject, row.detail)  # type: ignore[arg-type]
            for row in session.scalars(query)
        ]
