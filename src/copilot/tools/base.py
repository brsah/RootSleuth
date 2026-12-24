"""Types shared by all tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel
from sqlalchemy import Engine

from copilot.graph.client import GraphClient
from copilot.state import Evidence, TimeWindow
from copilot.vector.embeddings import Embedder

if TYPE_CHECKING:
    from copilot.tools.backends import MetricsBackend, TraceBackend

ServerName = Literal["metrics", "logs", "topology", "knowledge", "evidence"]
ALL = "all"
MAX_ITEMS = 12
MAX_TEXT = 400


class ToolInputError(ValueError):
    """The caller asked for something that doesn't exist. Retrying won't help."""


class ToolItem(BaseModel):
    """One result, citable by its evidence id."""

    evidence: Evidence
    data: dict[str, Any] = {}


class ToolOutput(BaseModel):
    items: list[ToolItem] = []
    note: str = ""


@dataclass(frozen=True)
class ToolContext:
    """Set by the application for one incident. Never visible to the LLM."""

    scenario_id: str
    system: str
    window: TimeWindow
    services: tuple[str, ...]
    metrics: MetricsBackend
    traces: TraceBackend
    engine: Engine
    graph: GraphClient
    embedder: Embedder


def check_service(ctx: ToolContext, service: str) -> str:
    if service not in ctx.services:
        raise ToolInputError(f"Unknown service {service!r}. Known: {', '.join(ctx.services)}")
    return service


def clamp_window(ctx: ToolContext, minutes: int) -> int:
    """Limit the lookback to the incident window; the rest is baseline."""
    longest = round((ctx.window.alert_at - ctx.window.start).total_seconds() / 60)
    return max(5, min(minutes, longest))


def shorten(text: str, limit: int = MAX_TEXT) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"
