"""Tables (SPEC.md section 4). Alembic owns the schema; keep the two in step."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, ClassVar

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Computed,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, declared_attr, mapped_column

EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM") or 384)


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSONB,
    }


class Searchable:
    """Columns shared by every searchable table."""

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(String(200))
    service: Mapped[str] = mapped_column(String(100))
    ts: Mapped[datetime]
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM))
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', content)", persisted=True)
    )


def _search_indexes(table: str) -> tuple[Index, ...]:
    return (
        Index(
            f"ix_{table}_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index(f"ix_{table}_tsv", "tsv", postgresql_using="gin"),
    )


class LogTemplate(Searchable, Base):
    __tablename__ = "log_templates"

    scenario_id: Mapped[str] = mapped_column(String(64))
    count: Mapped[int] = mapped_column(Integer)
    baseline_count: Mapped[int] = mapped_column(Integer)
    first_seen: Mapped[datetime]
    last_seen: Mapped[datetime]

    @declared_attr.directive
    def __table_args__(cls) -> tuple[Index, ...]:
        return (
            *_search_indexes("log_templates"),
            Index("ix_log_templates_scenario", "scenario_id", "service", "ts"),
        )


class RawLog(Base):
    __tablename__ = "raw_logs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    scenario_id: Mapped[str] = mapped_column(String(64))
    template_id: Mapped[int] = mapped_column(
        ForeignKey("log_templates.id", ondelete="CASCADE"), index=True
    )
    service: Mapped[str] = mapped_column(String(100))
    ts: Mapped[datetime]
    level: Mapped[str] = mapped_column(String(20))
    body: Mapped[str] = mapped_column(Text)
    trace_id: Mapped[str | None] = mapped_column(String(64))

    __table_args__ = (Index("ix_raw_logs_scenario", "scenario_id", "service", "ts"),)


class RunbookChunk(Searchable, Base):
    __tablename__ = "runbooks"

    @declared_attr.directive
    def __table_args__(cls) -> tuple[Index, ...]:
        return (*_search_indexes("runbooks"), Index("ix_runbooks_service_ts", "service", "ts"))


class PastIncidentRow(Searchable, Base):
    __tablename__ = "past_incidents"

    @declared_attr.directive
    def __table_args__(cls) -> tuple[Index, ...]:
        return (
            *_search_indexes("past_incidents"),
            Index("ix_past_incidents_service_ts", "service", "ts"),
        )


class ReviewRow(Base):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    incident_id: Mapped[str] = mapped_column(String(64), index=True)
    hypothesis: Mapped[dict[str, Any] | None]
    decision: Mapped[str] = mapped_column(String(20))
    reason: Mapped[str] = mapped_column(Text)
    reviewed_by: Mapped[str | None] = mapped_column(String(50))
    ts: Mapped[datetime]


class UserRow(Base):
    __tablename__ = "users"

    username: Mapped[str] = mapped_column(String(50), primary_key=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime]


class SessionRow(Base):
    __tablename__ = "sessions"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    username: Mapped[str] = mapped_column(
        ForeignKey("users.username", ondelete="CASCADE"), index=True
    )
    expires_at: Mapped[datetime]


class AuditRow(Base):
    """Who signed in or changed something, and when. The app only adds rows."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime]
    actor: Mapped[str] = mapped_column(String(50))
    action: Mapped[str] = mapped_column(String(40))
    subject: Mapped[str | None] = mapped_column(String(100))
    detail: Mapped[str | None] = mapped_column(Text)


class AlertRow(Base):
    """Every alert, shown as AL-<id>. `scenario_id` is empty for alerts that a user added."""

    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(BigInteger, Identity(start=1001), primary_key=True)
    scenario_id: Mapped[str | None] = mapped_column(String(64), unique=True)
    title: Mapped[str] = mapped_column(String(300))
    service: Mapped[str] = mapped_column(String(100))
    description: Mapped[str] = mapped_column(Text)
    severity: Mapped[str] = mapped_column(String(20))
    starts_at: Mapped[datetime]
    created_by: Mapped[str | None] = mapped_column(String(50))
    created_at: Mapped[datetime]


class InvestigationRow(Base):
    """Stores each run, so reports survive an API restart."""

    __tablename__ = "investigations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(20))
    alert_id: Mapped[int | None] = mapped_column(
        ForeignKey("alerts.id", name="fk_investigations_alert_id")
    )
    started_by: Mapped[str | None] = mapped_column(String(50))
    alert: Mapped[dict[str, Any]]
    report: Mapped[dict[str, Any] | None]
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]

    __table_args__ = (
        Index("ix_investigations_alert", "alert_id", "created_at"),
        Index(
            "uq_investigations_running",
            "alert_id",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
    )
