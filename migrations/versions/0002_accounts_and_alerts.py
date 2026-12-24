"""Accounts, sign-ins and saved alerts.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("username", sa.String(50), primary_key=True),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("created_at", TIME, nullable=False),
    )
    op.create_table(
        "sessions",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column(
            "username",
            sa.String(50),
            sa.ForeignKey("users.username", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("expires_at", TIME, nullable=False),
    )
    op.create_index("ix_sessions_username", "sessions", ["username"])
    op.create_table(
        "alerts",
        # Shown as AL-1001, AL-1002 and so on.
        sa.Column("id", sa.BigInteger, sa.Identity(start=1001), primary_key=True),
        sa.Column("scenario_id", sa.String(64), unique=True),
        sa.Column("title", sa.String(300), nullable=False),
        sa.Column("service", sa.String(100), nullable=False),
        sa.Column("description", sa.Text, nullable=False),
        sa.Column("severity", sa.String(20), nullable=False),
        sa.Column("starts_at", TIME, nullable=False),
        sa.Column("created_by", sa.String(50)),
        sa.Column("created_at", TIME, nullable=False),
    )
    op.add_column("investigations", sa.Column("alert_id", sa.BigInteger))
    op.add_column("investigations", sa.Column("started_by", sa.String(50)))
    op.create_foreign_key(
        "fk_investigations_alert_id", "investigations", "alerts", ["alert_id"], ["id"]
    )
    op.create_index("ix_investigations_alert", "investigations", ["alert_id", "created_at"])
    op.create_index(
        "uq_investigations_running",
        "investigations",
        ["alert_id"],
        unique=True,
        postgresql_where=sa.text("status = 'running'"),
    )
    op.add_column("reviews", sa.Column("reviewed_by", sa.String(50)))


def downgrade() -> None:
    op.drop_column("reviews", "reviewed_by")
    op.drop_index("uq_investigations_running", "investigations")
    op.drop_index("ix_investigations_alert", "investigations")
    op.drop_constraint("fk_investigations_alert_id", "investigations", type_="foreignkey")
    op.drop_column("investigations", "started_by")
    op.drop_column("investigations", "alert_id")
    op.drop_table("alerts")
    op.drop_table("sessions")
    op.drop_table("users")
