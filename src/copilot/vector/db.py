"""Database engines."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, create_engine

from copilot.config import Settings


def _engine(url: str, settings: Settings, options: str = "") -> Engine:
    connect_args: dict[str, Any] = {"connect_timeout": max(1, round(settings.db_timeout_s))}
    if options:
        connect_args["options"] = options
    return create_engine(url, pool_pre_ping=True, pool_size=5, connect_args=connect_args)


def writer_engine(settings: Settings) -> Engine:
    """For ingestion, reviews and stored reports."""
    return _engine(settings.database_url, settings)


def reader_engine(settings: Settings) -> Engine:
    """For tools. Uses a read-only account and read-only transactions."""
    timeout_ms = int(settings.db_timeout_s * 1000)
    options = f"-c default_transaction_read_only=on -c statement_timeout={timeout_ms}"
    return _engine(settings.database_ro_url, settings, options)
