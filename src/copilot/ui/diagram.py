"""Draws the service map in DOT, the Graphviz language. Kept apart from Streamlit for testing."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

Node = dict[str, Any]
# (fill, text, border). Every node has its own fill, so the map works on light and dark pages.
PLAIN = ("#e7e7e7", "#191919", "#9c9c9c")
FAULT = ("#dc3c3d", "#ffffff", "#dc3c3d")
AFFECTED = ("#fbb315", "#0b0b0b", "#fbb315")


def dependents(nodes: Sequence[Node], name: str) -> set[str]:
    """Everything that needs `name`, directly or through other services."""
    found: set[str] = set()
    waiting = [name]
    while waiting:
        target = waiting.pop()
        for node in nodes:
            if target in node["depends_on"] and node["name"] not in found | {name}:
                found.add(node["name"])
                waiting.append(node["name"])
    return found


def to_dot(nodes: Sequence[Node], fault: str | None = None, alert: str | None = None) -> str:
    """Mark where the fault starts, which service raised the alert, and what is at risk."""
    affected = dependents(nodes, fault) if fault else set()
    lines = [
        "digraph services {",
        'rankdir=LR; bgcolor="transparent"; nodesep=0.18; ranksep=0.7;',
        'node [shape=box, style="filled,rounded", fontname="sans-serif", fontsize=12, '
        "height=0.36, margin=0.12];",
        'edge [color="#8a8a8a", arrowsize=0.6];',
    ]
    for node in nodes:
        name = node["name"]
        fill, ink, border = PLAIN
        label = name
        if name in affected:
            fill, ink, border = AFFECTED
        if name == fault:
            fill, ink, border = FAULT
            label += "\nfault starts here"
        if name == alert:
            label += "\nalert"
        shape = ', shape=cylinder, style="filled"' if node["kind"] == "database" else ""
        lines.append(
            f"{_quote(name)} [label={_quote(label)}, fillcolor={_quote(fill)}, "
            f"fontcolor={_quote(ink)}, color={_quote(border)}{shape}];"
        )
        for target in node["depends_on"]:
            on_path = fault and name in affected and (target == fault or target in affected)
            strong = ' [color="#d28e05", penwidth=2]' if on_path else ""
            lines.append(f"{_quote(name)} -> {_quote(target)}{strong};")
    return "\n".join([*lines, "}"])


def _quote(value: str) -> str:
    """A JSON string is also a valid DOT string, so a name can't break out of it."""
    return json.dumps(value, ensure_ascii=False)
