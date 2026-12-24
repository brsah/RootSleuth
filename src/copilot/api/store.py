"""Stores alerts, investigations and reviews, and records each change in the audit trail."""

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

from copilot.api import audit
from copilot.state import Alert, Hypothesis, Outcome, Report, RunStats
from copilot.vector.models import AlertRow, InvestigationRow, ReviewRow

Status = Literal["running", "done", "failed", "accepted", "rejected"]
Decision = Literal["accept", "reject"]
MAX_ALERTS = 500
MAX_RUNS = 500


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
class Review:
    decision: Decision
    reason: str
    reviewed_by: str | None
    at: datetime


@dataclass(frozen=True)
class Investigation:
    id: str
    status: Status
    alert: Alert
    report: Report | None = None
    error: str | None = None
    alert_id: int | None = None
    started_by: str | None = None
    started_at: datetime | None = None
    review: Review | None = None


@dataclass(frozen=True)
class Run:
    """One line in the list of all investigations, without the full report."""

    id: str
    alert_id: int | None
    alert: Alert
    status: Status
    started_by: str | None
    started_at: datetime
    outcome: Outcome | None = None
    summary: str | None = None
    cause: Hypothesis | None = None  # the accepted one, or else the most likely one
    stats: RunStats | None = None
    review: Review | None = None


class AlreadyReviewed(RuntimeError):
    pass


class AlreadyRunning(RuntimeError):
    pass


class Store(Protocol):
    def add_alert(self, alert: Alert, created_by: str) -> int: ...

    def alerts(self) -> list[SavedAlert]: ...

    def alert(self, alert_id: int) -> SavedAlert | None: ...

    def investigations(self, alert_id: int) -> list[Investigation]: ...

    def runs(self) -> list[Run]: ...

    def audit(self, *, include_accounts: bool) -> list[audit.AuditEvent]: ...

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
            number = session.execute(
                insert(AlertRow).values(values).returning(AlertRow.id)
            ).scalar_one()
            audit.record(session, created_by, "alert_added", f"AL-{number}", alert.title)
            return number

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
        return self._investigations(InvestigationRow.alert_id == alert_id)

    def _investigations(self, condition: Any) -> list[Investigation]:
        query = (
            select(InvestigationRow, ReviewRow)
            .outerjoin(ReviewRow, ReviewRow.incident_id == InvestigationRow.id)
            .where(condition)
            .order_by(InvestigationRow.created_at.desc())
            .limit(20)
        )
        with Session(self._engine) as session:
            return [_to_investigation(row, review) for row, review in session.execute(query)]

    def runs(self) -> list[Run]:
        """The newest investigations of all alerts."""
        report = InvestigationRow.report
        query = (
            select(
                InvestigationRow.id,
                InvestigationRow.alert_id,
                InvestigationRow.alert,
                InvestigationRow.status,
                InvestigationRow.started_by,
                InvestigationRow.created_at,
                report["outcome"].astext.label("outcome"),
                report["summary"].astext.label("summary"),
                report["hypotheses"][0].label("cause"),
                report["stats"].label("stats"),
                ReviewRow,
            )
            .outerjoin(ReviewRow, ReviewRow.incident_id == InvestigationRow.id)
            .order_by(InvestigationRow.created_at.desc())
            .limit(MAX_RUNS)
        )
        with Session(self._engine) as session:
            return [_to_run(row) for row in session.execute(query)]

    def audit(self, *, include_accounts: bool) -> list[audit.AuditEvent]:
        return audit.read(self._engine, include_accounts=include_accounts)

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
                audit.record(session, started_by, "investigation_started", f"AL-{saved.id}")
        except IntegrityError as exc:
            raise AlreadyRunning(saved.id) from exc

    def finish(self, incident_id: str, report: Report | None, error: str | None) -> None:
        with Session(self._engine) as session, session.begin():
            alert_id = session.scalar(
                update(InvestigationRow)
                .where(InvestigationRow.id == incident_id)
                .values(
                    status="done" if report else "failed",
                    report=report.model_dump(mode="json") if report else None,
                    error=error,
                    updated_at=datetime.now(UTC),
                )
                .returning(InvestigationRow.alert_id)
            )
            audit.record(
                session,
                audit.SYSTEM,
                "investigation_finished" if report else "investigation_failed",
                _subject(alert_id, incident_id),
                report.summary if report else error,
            )

    def get(self, incident_id: str) -> Investigation | None:
        return next(iter(self._investigations(InvestigationRow.id == incident_id)), None)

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
                .returning(InvestigationRow.alert_id)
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
            audit.record(
                session,
                reviewed_by,
                "report_accepted" if decision == "accept" else "report_rejected",
                _subject(changed[0].alert_id, incident_id),
                reason,
            )

    def fail_interrupted(self) -> int:
        """Mark runs that a restart cut off, so nobody waits for them."""
        error = "The API restarted during this run"
        with Session(self._engine) as session, session.begin():
            rows = session.execute(
                update(InvestigationRow)
                .where(InvestigationRow.status == "running")
                .values(status="failed", error=error)
                .returning(InvestigationRow.id, InvestigationRow.alert_id)
            ).all()
            for row in rows:
                subject = _subject(row.alert_id, row.id)
                audit.record(session, audit.SYSTEM, "investigation_failed", subject, error)
            return len(rows)


def _alert_values(alert: Alert) -> dict[str, Any]:
    return {**alert.model_dump(), "created_at": datetime.now(UTC)}


def _to_alert(row: AlertRow) -> Alert:
    return Alert.model_validate({name: getattr(row, name) for name in Alert.model_fields})


def _subject(alert_id: int | None, incident_id: str) -> str:
    return f"AL-{alert_id}" if alert_id else incident_id


def _to_review(row: ReviewRow | None) -> Review | None:
    if row is None:
        return None
    decision: Decision = "accept" if row.decision == "accept" else "reject"
    return Review(decision, row.reason, row.reviewed_by, row.ts)


def _to_run(row: Any) -> Run:
    accepted = row.ReviewRow.hypothesis if row.ReviewRow else None
    cause = accepted or row.cause
    return Run(
        id=row.id,
        alert_id=row.alert_id,
        alert=Alert.model_validate(row.alert),
        status=row.status,
        started_by=row.started_by,
        started_at=row.created_at,
        outcome=Outcome(row.outcome) if row.outcome else None,
        summary=row.summary,
        cause=Hypothesis.model_validate(cause) if cause else None,
        stats=RunStats.model_validate(row.stats) if row.stats else None,
        review=_to_review(row.ReviewRow),
    )


def _to_investigation(row: InvestigationRow, review: ReviewRow | None) -> Investigation:
    return Investigation(
        id=row.id,
        status=row.status,  # type: ignore[arg-type]
        alert=Alert.model_validate(row.alert),
        report=Report.model_validate(row.report) if row.report else None,
        error=row.error,
        alert_id=row.alert_id,
        started_by=row.started_by,
        started_at=row.created_at,
        review=_to_review(review),
    )
