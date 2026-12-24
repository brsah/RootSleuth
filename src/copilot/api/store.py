"""Stores investigations and reviews."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol

from sqlalchemy import Engine, func, insert, select, update
from sqlalchemy.orm import Session

from copilot.state import Alert, Hypothesis, Report
from copilot.vector.models import InvestigationRow, ReviewRow

Status = Literal["running", "done", "failed", "accepted", "rejected"]
Decision = Literal["accept", "reject"]


@dataclass(frozen=True)
class Investigation:
    id: str
    status: Status
    alert: Alert
    report: Report | None = None
    error: str | None = None


class AlreadyReviewed(RuntimeError):
    pass


class Store(Protocol):
    def create(self, incident_id: str, alert: Alert) -> None: ...

    def finish(self, incident_id: str, report: Report | None, error: str | None) -> None: ...

    def get(self, incident_id: str) -> Investigation | None: ...

    def recent(self, limit: int) -> list[Investigation]: ...

    def started_since(self, moment: datetime) -> int: ...

    def review(
        self, incident_id: str, decision: Decision, reason: str, hypothesis: Hypothesis | None
    ) -> None: ...

    def fail_interrupted(self) -> int: ...


class PostgresStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create(self, incident_id: str, alert: Alert) -> None:
        now = datetime.now(UTC)
        with Session(self._engine) as session, session.begin():
            session.add(
                InvestigationRow(
                    id=incident_id,
                    status="running",
                    alert=alert.model_dump(mode="json"),
                    created_at=now,
                    updated_at=now,
                )
            )

    def finish(self, incident_id: str, report: Report | None, error: str | None) -> None:
        with Session(self._engine) as session, session.begin():
            session.execute(
                update(InvestigationRow)
                .where(InvestigationRow.id == incident_id)
                .values(
                    status="done" if report else "failed",
                    report=report.model_dump(mode="json") if report else None,
                    error=error,
                    updated_at=datetime.now(UTC),
                )
            )

    def get(self, incident_id: str) -> Investigation | None:
        with Session(self._engine) as session:
            row = session.get(InvestigationRow, incident_id)
            return _to_investigation(row) if row else None

    def recent(self, limit: int) -> list[Investigation]:
        query = select(InvestigationRow).order_by(InvestigationRow.created_at.desc()).limit(limit)
        with Session(self._engine) as session:
            return [_to_investigation(row) for row in session.scalars(query)]

    def started_since(self, moment: datetime) -> int:
        query = select(func.count()).where(InvestigationRow.created_at >= moment)
        with Session(self._engine) as session:
            return session.scalar(query) or 0

    def review(
        self, incident_id: str, decision: Decision, reason: str, hypothesis: Hypothesis | None
    ) -> None:
        """Save a decision once. The status check stops two people reviewing at the same time."""
        now = datetime.now(UTC)
        with Session(self._engine) as session, session.begin():
            changed = session.execute(
                update(InvestigationRow)
                .where(InvestigationRow.id == incident_id, InvestigationRow.status == "done")
                .values(status=f"{decision}ed", updated_at=now)
                .returning(InvestigationRow.id)
            ).all()
            if not changed:
                raise AlreadyReviewed(incident_id)
            session.execute(
                insert(ReviewRow).values(
                    incident_id=incident_id,
                    decision=decision,
                    reason=reason,
                    hypothesis=hypothesis.model_dump(mode="json") if hypothesis else None,
                    ts=now,
                )
            )

    def fail_interrupted(self) -> int:
        """Mark runs that a restart cut off, so nobody waits for them."""
        with Session(self._engine) as session, session.begin():
            rows = session.execute(
                update(InvestigationRow)
                .where(InvestigationRow.status == "running")
                .values(status="failed", error="The API restarted during this run")
                .returning(InvestigationRow.id)
            ).all()
            return len(rows)


def _to_investigation(row: InvestigationRow) -> Investigation:
    return Investigation(
        id=row.id,
        status=row.status,  # type: ignore[arg-type]
        alert=Alert.model_validate(row.alert),
        report=Report.model_validate(row.report) if row.report else None,
        error=row.error,
    )
