"""Create the tables from SPEC.md section 4.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR

from copilot.vector.models import EMBEDDING_DIM

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)


def _searchable(table: str, *extra: sa.Column) -> None:
    op.create_table(
        table,
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("source_id", sa.String(200), nullable=False),
        sa.Column("service", sa.String(100), nullable=False),
        sa.Column("ts", TIME, nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        sa.Column("tsv", TSVECTOR, sa.Computed("to_tsvector('english', content)", persisted=True)),
        *extra,
    )
    op.create_index(
        f"ix_{table}_embedding",
        table,
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(f"ix_{table}_tsv", table, ["tsv"], postgresql_using="gin")


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    _searchable(
        "log_templates",
        sa.Column("scenario_id", sa.String(64), nullable=False),
        sa.Column("count", sa.Integer, nullable=False),
        sa.Column("baseline_count", sa.Integer, nullable=False),
        sa.Column("first_seen", TIME, nullable=False),
        sa.Column("last_seen", TIME, nullable=False),
    )
    op.create_index("ix_log_templates_scenario", "log_templates", ["scenario_id", "service", "ts"])
    op.create_table(
        "raw_logs",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("scenario_id", sa.String(64), nullable=False),
        sa.Column(
            "template_id",
            sa.BigInteger,
            sa.ForeignKey("log_templates.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("service", sa.String(100), nullable=False),
        sa.Column("ts", TIME, nullable=False),
        sa.Column("level", sa.String(20), nullable=False),
        sa.Column("body", sa.Text, nullable=False),
        sa.Column("trace_id", sa.String(64)),
    )
    op.create_index("ix_raw_logs_scenario", "raw_logs", ["scenario_id", "service", "ts"])
    op.create_index("ix_raw_logs_template_id", "raw_logs", ["template_id"])
    for table in ("runbooks", "past_incidents"):
        _searchable(table)
        op.create_index(f"ix_{table}_service_ts", table, ["service", "ts"])
    op.create_table(
        "reviews",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("incident_id", sa.String(64), nullable=False),
        sa.Column("hypothesis", JSONB),
        sa.Column("decision", sa.String(20), nullable=False),
        sa.Column("reason", sa.Text, nullable=False),
        sa.Column("ts", TIME, nullable=False),
    )
    op.create_index("ix_reviews_incident_id", "reviews", ["incident_id"])
    op.create_table(
        "investigations",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("alert", JSONB, nullable=False),
        sa.Column("report", JSONB),
        sa.Column("error", sa.Text),
        sa.Column("created_at", TIME, nullable=False),
        sa.Column("updated_at", TIME, nullable=False),
    )
    # The tools' account may read only what agents are allowed to search.
    op.execute(
        "DO $$ BEGIN IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'copilot_ro') THEN "
        "GRANT SELECT ON log_templates, raw_logs, runbooks, past_incidents TO copilot_ro; "
        "END IF; END $$"
    )


def downgrade() -> None:
    for table in (
        "investigations",
        "reviews",
        "past_incidents",
        "runbooks",
        "raw_logs",
        "log_templates",
    ):
        op.drop_table(table)
