"""Stores alerts, investigations and reviews."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from sqlalchemy import Engine, insert, select, update
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from copilot.state import Alert, Hypothesis, Report
from copilot.vector.models import AlertRow, InvestigationRow, ReviewRow

Status = Literal["running", "done", "failed", "accepted", "rejected"]
Decision = Literal["accept", "reject"]
MAX_ALERTS = 500


@dataclass(frozen=True)
class SavedAlert:
    id: int
    alert: Alert
    scenario_id: str | None = None  # None for alerts that a user added
    created_by: str | None = None
    # From the newest investigation
    status: Status | None = None
    summary: str | None = None


@dataclass(frozen=True)
class Investigation:
    id: str
    status: Status
    alert: Alert
    report: Report | None = None
    error: str | None = None
    alert_id: int | None = None
    started_by: str | None = None


class AlreadyReviewed(RuntimeError):
    pass


class AlreadyRunning(RuntimeError):
    pass


class Store(Protocol):
    def add_alert(self, alert: Alert, created_by: str) -> int: ...

    def alerts(self) -> list[SavedAlert]: ...

    def alert(self, alert_id: int) -> SavedAlert | None: ...

    def investigations(self, alert_id: int) -> list[Investigation]: ...

    def create(self, incident_id: str, saved: SavedAlert, started_by: str) -> None: ...

    def finish(self, incident_id: str, report: Report | None, error: str | None) -> None: ...

    def get(self, incident_id: str) -> Investigation | None: ...

    def review(
        self,
        incident_id: str,
        decision: Decision,
        reason: str,
        hypothesis: Hypothesis | None,
        reviewed_by: str,
    ) -> None: ...

    def fail_interrupted(self) -> int: ...


class PostgresStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    # --- Alerts ---------------------------------------------------------------

    def add_alert(self, alert: Alert, created_by: str) -> int:
        values = _alert_values(alert) | {"created_by": created_by}
        with Session(self._engine) as session, session.begin():
            return session.execute(
                insert(AlertRow).values(values).returning(AlertRow.id)
            ).scalar_one()

    def add_scenarios(self, alerts: Sequence[tuple[str, Alert]]) -> int:
        """Save the alerts of scenarios that are not saved yet. Existing ones keep their number."""
        with Session(self._engine) as session, session.begin():
            known = set(session.scalars(select(AlertRow.scenario_id)))
            new = [
                _alert_values(alert) | {"scenario_id": name}
                for name, alert in alerts
                if name not in known
            ]
            if new:
                session.execute(pg_insert(AlertRow).on_conflict_do_nothing(), new)
            return len(new)

    def alerts(self) -> list[SavedAlert]:
        return self._alerts()

    def alert(self, alert_id: int) -> SavedAlert | None:
        return next(iter(self._alerts(AlertRow.id == alert_id)), None)

    def _alerts(self, *conditions: Any) -> list[SavedAlert]:
        newest = (
            select(
                InvestigationRow.alert_id,
                InvestigationRow.status,
                InvestigationRow.report["summary"].astext.label("summary"),
            )
            .ext(distinct_on(InvestigationRow.alert_id))
            .order_by(InvestigationRow.alert_id, InvestigationRow.created_at.desc())
            .subquery()
        )
        query = (
            select(AlertRow, newest.c.status, newest.c.summary)
            .outerjoin(newest, newest.c.alert_id == AlertRow.id)
            .where(*conditions)
            .order_by(AlertRow.id.desc())
            .limit(MAX_ALERTS)
        )
        with Session(self._engine) as session:
            return [
                SavedAlert(row.id, _to_alert(row), row.scenario_id, row.created_by, status, text)
                for row, status, text in session.execute(query)
            ]

    # --- Investigations ---------------------------------------------------------

    def investigations(self, alert_id: int) -> list[Investigation]:
        query = (
            select(InvestigationRow)
            .where(InvestigationRow.alert_id == alert_id)
            .order_by(InvestigationRow.created_at.desc())
            .limit(20)
        )
        with Session(self._engine) as session:
            return [_to_investigation(row) for row in session.scalars(query)]

    def create(self, incident_id: str, saved: SavedAlert, started_by: str) -> None:
        """A unique index allows one running investigation per alert."""
        now = datetime.now(UTC)
        try:
            with Session(self._engine) as session, session.begin():
                session.add(
                    InvestigationRow(
                        id=incident_id,
                        status="running",
                        alert=saved.alert.model_dump(mode="json"),
                        alert_id=saved.id,
                        started_by=started_by,
                        created_at=now,
                        updated_at=now,
                    )
                )
        except IntegrityError as exc:
            raise AlreadyRunning(saved.id) from exc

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

    def review(
        self,
        incident_id: str,
        decision: Decision,
        reason: str,
        hypothesis: Hypothesis | None,
        reviewed_by: str,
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
                    reviewed_by=reviewed_by,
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


def _alert_values(alert: Alert) -> dict[str, Any]:
    return {**alert.model_dump(), "created_at": datetime.now(UTC)}


def _to_alert(row: AlertRow) -> Alert:
    return Alert.model_validate({name: getattr(row, name) for name in Alert.model_fields})


def _to_investigation(row: InvestigationRow) -> Investigation:
    return Investigation(
        id=row.id,
        status=row.status,  # type: ignore[arg-type]
        alert=Alert.model_validate(row.alert),
        report=Report.model_validate(row.report) if row.report else None,
        error=row.error,
        alert_id=row.alert_id,
        started_by=row.started_by,
    )
