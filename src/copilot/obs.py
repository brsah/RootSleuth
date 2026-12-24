"""Structured step logs and optional Langfuse tracing."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, Protocol

log = logging.getLogger("copilot")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    log.handlers = [handler]
    log.setLevel(level.upper())
    log.propagate = False
    # The MCP SDK logs a traceback for each failed tool call; we log failures ourselves.
    logging.getLogger("mcp").setLevel(logging.CRITICAL)


def log_step(event: str, *, incident_id: str, agent: str, **fields: Any) -> None:
    """Log one step. SPEC.md asks for incident id, agent, latency and tokens on each."""
    log.info(event, extra={"fields": {"incident_id": incident_id, "agent": agent, **fields}})


class Span(Protocol):
    def update(self, **fields: Any) -> Any: ...


class NullSpan:
    def update(self, **fields: Any) -> None:
        return None


class Tracer:
    """Sends spans to Langfuse when its keys are set, and does nothing otherwise."""

    def __init__(self, client: Any = None) -> None:
        self._client = client

    @classmethod
    def from_env(cls) -> Tracer:
        if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
            return cls()
        from langfuse import Langfuse

        return cls(Langfuse())

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @contextmanager
    def span(self, name: str, as_type: str = "span", **fields: Any) -> Iterator[Span]:
        if self._client is None:
            yield NullSpan()
            return
        with self._client.start_as_current_observation(
            name=name, as_type=as_type, **fields
        ) as observation:
            yield observation

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()
