"""Turn log lines into patterns by masking the parts that vary."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from copilot.scenarios.format import LogLine
from copilot.state import TimeWindow

_MASKS = (
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<id>"),
    (re.compile(r"\b\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:?\d\d)?"), "<time>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<ip>"),
    (re.compile(r"\b(?=[0-9a-f]*\d)[0-9a-f]{12,}\b", re.I), "<id>"),
    (re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?=(?:ms|s|MB|GB|KB|%|MiB|GiB)?(?![\w]))"), "<n>"),
)
MAX_TEMPLATE_CHARS = 1000


def to_template(body: str) -> str:
    text = " ".join(body.split())
    for pattern, replacement in _MASKS:
        text = pattern.sub(replacement, text)
    return text[:MAX_TEMPLATE_CHARS]


@dataclass
class TemplateGroup:
    service: str
    content: str
    lines: list[LogLine] = field(default_factory=list)
    count: int = 0
    baseline_count: int = 0


def group_logs(logs: Sequence[LogLine], window: TimeWindow) -> list[TemplateGroup]:
    """Group lines by service, level and pattern. Lines outside the window are dropped."""
    groups: dict[tuple[str, str], TemplateGroup] = {}
    for line in logs:
        if not window.baseline_start <= line.ts <= window.end:
            continue
        content = f"[{line.level.upper()}] {to_template(line.body)}"
        group = groups.setdefault(
            (line.service, content), TemplateGroup(service=line.service, content=content)
        )
        group.lines.append(line)
        if line.ts >= window.start:
            group.count += 1
        else:
            group.baseline_count += 1
    return list(groups.values())
