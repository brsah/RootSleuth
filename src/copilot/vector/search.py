"""Hybrid search: vector and full-text queries merged with reciprocal rank fusion."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import Connection, Engine, Select, func, select, text

from copilot.vector.embeddings import Embedder
from copilot.vector.models import LogTemplate, PastIncidentRow, RawLog, RunbookChunk

RRF_K = 60
CANDIDATES = 40
KnowledgeTable = type[RunbookChunk] | type[PastIncidentRow]


def fuse(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Merge ranked id lists. Ids near the top of several lists come first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


def to_or_query(query: str) -> str:
    """Build a tsquery that matches any word, since agents write long queries."""
    words = dict.fromkeys(re.findall(r"[A-Za-z0-9_]{2,}", query))
    return " | ".join(list(words)[:30])


def _tune_hnsw(connection: Connection) -> None:
    """Filtered HNSW scans can return too few rows, so search more of the index."""
    connection.execute(text("SET LOCAL hnsw.ef_search = 200"))
    version = connection.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )
    if tuple(int(part) for part in str(version).split(".")[:2]) >= (0, 8):
        connection.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))


def _ranked_ids(
    connection: Connection, table: Any, base: Select[Any], query: str, vector: list[float]
) -> list[int]:
    by_vector = connection.scalars(
        base.order_by(table.embedding.cosine_distance(vector)).limit(CANDIDATES)
    ).all()
    rankings = [list(by_vector)]
    if words := to_or_query(query):
        tsquery = func.to_tsquery("english", words)
        by_text = connection.scalars(
            base.where(table.tsv.bool_op("@@")(tsquery))
            .order_by(func.ts_rank_cd(table.tsv, tsquery).desc(), table.id)
            .limit(CANDIDATES)
        ).all()
        rankings.append(list(by_text))
    return fuse(rankings)


def search_logs(
    engine: Engine,
    embedder: Embedder,
    *,
    scenario_id: str,
    service: str | None,
    query: str,
    start: datetime,
    end: datetime,
    limit: int,
) -> list[dict[str, Any]]:
    """Find log patterns of one scenario that were active in the period."""
    base = select(LogTemplate.id).where(
        LogTemplate.scenario_id == scenario_id,
        LogTemplate.first_seen <= end,
        LogTemplate.last_seen >= start,
    )
    if service:
        base = base.where(LogTemplate.service == service)
    vector = embedder.embed([query])[0] if query.strip() else None
    with engine.connect() as connection:
        if vector is None:
            growth = LogTemplate.count - LogTemplate.baseline_count
            ids = list(connection.scalars(base.order_by(growth.desc(), LogTemplate.id)).all())
        else:
            _tune_hnsw(connection)
            ids = _ranked_ids(connection, LogTemplate, base, query, vector)
        return _fetch(connection, LogTemplate, ids[:limit])


def search_knowledge(
    engine: Engine, embedder: Embedder, table: KnowledgeTable, query: str, limit: int
) -> list[dict[str, Any]]:
    vector = embedder.embed([query])[0]
    with engine.connect() as connection:
        _tune_hnsw(connection)
        ids = _ranked_ids(connection, table, select(table.id), query, vector)
        return _fetch(connection, table, ids[:limit])


def search_words(
    engine: Engine, table: KnowledgeTable, query: str, limit: int
) -> list[dict[str, Any]]:
    """Full-text search only, so it needs no embedding and costs nothing. No words: list all."""
    words = to_or_query(query)
    with engine.connect() as connection:
        if words:
            tsquery = func.to_tsquery("english", words)
            found = (
                select(table.id)
                .where(table.tsv.bool_op("@@")(tsquery))
                .order_by(func.ts_rank_cd(table.tsv, tsquery).desc(), table.id)
            )
        elif query.strip():
            return []
        else:
            found = select(table.id).order_by(table.source_id, table.id)
        return _fetch(connection, table, connection.scalars(found.limit(limit)).all())


def get_log_template(
    engine: Engine, scenario_id: str, template_id: int, samples: int
) -> dict[str, Any] | None:
    """Return one pattern with original lines, only if it belongs to the scenario."""
    with engine.connect() as connection:
        owner = connection.scalar(
            select(LogTemplate.scenario_id).where(LogTemplate.id == template_id)
        )
        if owner != scenario_id:
            return None
        row = _fetch(connection, LogTemplate, [template_id])[0]
        lines = connection.execute(
            select(RawLog.ts, RawLog.level, RawLog.body, RawLog.trace_id)
            .where(RawLog.scenario_id == scenario_id, RawLog.template_id == template_id)
            .order_by(RawLog.ts.desc())
            .limit(samples)
        ).mappings()
        return {**row, "samples": [dict(line) for line in lines]}


def get_knowledge(engine: Engine, table: KnowledgeTable, row_id: int) -> dict[str, Any] | None:
    with engine.connect() as connection:
        rows = _fetch(connection, table, [row_id])
    return rows[0] if rows else None


def _fetch(connection: Connection, table: Any, ids: Sequence[int]) -> list[dict[str, Any]]:
    """Load rows in the order of `ids`, without the embedding columns."""
    if not ids:
        return []
    columns = [c for c in table.__table__.columns if c.name not in ("embedding", "tsv")]
    rows = connection.execute(select(*columns).where(table.id.in_(ids))).mappings()
    by_id = {row["id"]: dict(row) for row in rows}
    return [by_id[i] for i in ids if i in by_id]
