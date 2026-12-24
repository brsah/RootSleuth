"""Load logs, runbooks and past incidents into PostgreSQL."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import Engine, delete, insert
from sqlalchemy.orm import Session

from copilot.scenarios.format import LogLine, PastIncident, Runbook
from copilot.state import TimeWindow
from copilot.vector.embeddings import Embedder
from copilot.vector.models import LogTemplate, PastIncidentRow, RawLog, RunbookChunk
from copilot.vector.templates import group_logs

MAX_CHUNK_CHARS = 1200


def load_logs(
    engine: Engine,
    embedder: Embedder,
    scenario_id: str,
    logs: Sequence[LogLine],
    window: TimeWindow,
) -> int:
    """Replace the logs of one scenario. Returns the number of patterns."""
    groups = group_logs(logs, window)
    vectors = embedder.embed([group.content for group in groups]) if groups else []
    with Session(engine) as session, session.begin():
        session.execute(delete(RawLog).where(RawLog.scenario_id == scenario_id))
        session.execute(delete(LogTemplate).where(LogTemplate.scenario_id == scenario_id))
        rows: list[dict[str, object]] = []
        for number, (group, vector) in enumerate(zip(groups, vectors, strict=True)):
            times = [line.ts for line in group.lines]
            template = LogTemplate(
                source_id=f"{scenario_id}:{number}",
                scenario_id=scenario_id,
                service=group.service,
                ts=min(times),
                content=group.content,
                embedding=vector,
                count=group.count,
                baseline_count=group.baseline_count,
                first_seen=min(times),
                last_seen=max(times),
            )
            session.add(template)
            session.flush()
            rows.extend(
                {
                    "scenario_id": scenario_id,
                    "template_id": template.id,
                    "service": line.service,
                    "ts": line.ts,
                    "level": line.level[:20],
                    "body": line.body,
                    "trace_id": line.trace_id,
                }
                for line in group.lines
            )
        if rows:
            session.execute(insert(RawLog), rows)
    return len(groups)


def chunk_markdown(body: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split at `## ` headings, then at paragraphs if a section is still too long."""
    sections: list[str] = []
    for line in body.splitlines():
        if line.startswith("## ") or not sections:
            sections.append(line)
        else:
            sections[-1] += f"\n{line}"
    chunks: list[str] = []
    for section in sections:
        current = ""
        for paragraph in section.split("\n\n"):
            if current and len(current) + len(paragraph) > limit:
                chunks.append(current.strip())
                current = ""
            current += f"{paragraph}\n\n"
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def load_runbooks(engine: Engine, embedder: Embedder, runbooks: Sequence[Runbook]) -> int:
    """Replace all runbooks. Returns the number of chunks."""
    now = datetime.now(UTC)
    rows = [
        {
            "source_id": f"{runbook.id}#{number}",
            "service": runbook.services[0] if len(runbook.services) == 1 else "all",
            "ts": now,
            "content": f"{runbook.title}\n{chunk}",
        }
        for runbook in runbooks
        for number, chunk in enumerate(chunk_markdown(runbook.body))
    ]
    _replace(engine, embedder, RunbookChunk, rows, replace=True)
    return len(rows)


def load_past_incidents(
    engine: Engine, embedder: Embedder, incidents: Sequence[PastIncident], *, replace: bool
) -> None:
    """Add incidents, or reset the table to exactly this set."""
    rows = [
        {"source_id": i.id, "service": i.service, "ts": i.at, "content": i.text} for i in incidents
    ]
    _replace(engine, embedder, PastIncidentRow, rows, replace=replace)


def _replace(
    engine: Engine,
    embedder: Embedder,
    table: type[RunbookChunk] | type[PastIncidentRow],
    rows: list[dict[str, object]],
    *,
    replace: bool,
) -> None:
    vectors = embedder.embed([str(row["content"]) for row in rows]) if rows else []
    values = [{**row, "embedding": vector} for row, vector in zip(rows, vectors, strict=True)]
    with Session(engine) as session, session.begin():
        if replace:
            session.execute(delete(table))
        if values:
            session.execute(insert(table), values)
