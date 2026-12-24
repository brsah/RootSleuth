"""Rules from CLAUDE.md that code review could miss."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from copilot.config import ROOT
from copilot.graph import queries
from copilot.tools.server import TOOLS

SOURCE = ROOT / "src" / "copilot"
FILES = sorted(SOURCE.rglob("*.py"))


def imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {name.name for name in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add(node.module or "")
    return found


def test_only_evals_reads_the_answers() -> None:
    for path in FILES:
        # leakage.py lists the file name as text that must not appear in telemetry.
        if path.name != "leakage.py":
            assert "truth" not in path.read_text(encoding="utf-8").lower(), path
        assert not any(name.split(".")[0] == "evals" for name in imports(path)), path


def test_agents_reach_data_only_through_tools() -> None:
    banned = (
        "copilot.graph",
        "copilot.vector",
        "sqlalchemy",
        "neo4j",
        "httpx",
        "copilot.scenarios",
    )
    for path in (SOURCE / "agents").glob("*.py"):
        assert not any(name.startswith(banned) for name in imports(path)), path


def test_cypher_lives_in_queries_only() -> None:
    cypher = re.compile(r"\b(MATCH|MERGE|UNWIND) \(?[\w$(]")
    for path in FILES:
        if path != SOURCE / "graph" / "queries.py":
            assert not cypher.search(path.read_text(encoding="utf-8")), path


def test_cypher_is_never_formatted() -> None:
    tree = ast.parse((SOURCE / "graph" / "queries.py").read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.JoinedStr | ast.Call | ast.BinOp)]


def test_read_queries_do_not_write() -> None:
    write = re.compile(r"\b(CREATE|MERGE|DELETE|SET|REMOVE|DROP)\b")
    names = ("PING", "LIST_SERVICES", "DEPENDENCIES", "BLAST_RADIUS", "RECENT_CHANGES")
    for name in (*names, "CHANGE_BY_ID"):
        assert not write.search(getattr(queries, name)), name


def test_tool_modules_never_write() -> None:
    for path in (SOURCE / "tools").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\.write\(|insert\(|update\(|delete\(|writer_engine", text), path


def test_there_is_no_general_query_tool() -> None:
    names = {tool.__name__ for tools in TOOLS.values() for tool in tools}
    assert names == {
        "get_metric",
        "search_logs",
        "get_dependencies",
        "get_blast_radius",
        "get_recent_changes",
        "get_trace_problems",
        "search_runbooks",
        "find_similar_incidents",
        "get_evidence",
    }


def test_prompts_are_not_inline() -> None:
    for path in (SOURCE / "agents").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not node.value.startswith("You "), path
