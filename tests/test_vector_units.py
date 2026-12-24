"""Vector code that needs no database."""

from __future__ import annotations

import math
from datetime import timedelta

import pytest

from copilot.scenarios.format import LogLine
from copilot.state import TimeWindow
from copilot.vector.embeddings import HashEmbedder
from copilot.vector.ingest import chunk_markdown
from copilot.vector.search import fuse, to_or_query
from copilot.vector.templates import group_logs, to_template


@pytest.mark.parametrize(
    ("one", "two"),
    [
        ("took 12 ms", "took 480 ms"),
        ("took 12ms", "took 480ms"),
        ("client 10.0.0.1:5000 left", "client 10.9.8.7:61000 left"),
        ("order 1f0c9a7be2d34455", "order 99ab01cd23ef4567"),
        (
            "id 123e4567-e89b-12d3-a456-426614174000",
            "id 00000000-e89b-12d3-a456-426614174999",
        ),
        ("at 2026-09-01T10:00:00Z", "at 2026-10-02T11:30:09.123Z"),
    ],
)
def test_lines_that_differ_only_in_values_share_a_template(one: str, two: str) -> None:
    assert to_template(one) == to_template(two)


def test_templates_keep_the_words_that_matter() -> None:
    assert to_template("ECONNREFUSED calling payment-v2:50051") == (
        "ECONNREFUSED calling payment-v2:<n>"
    )
    assert to_template("a refused") != to_template("a timed out")


def test_group_logs_counts_incident_and_baseline(window: TimeWindow) -> None:
    def line(minutes: int, body: str) -> LogLine:
        ts = window.alert_at + timedelta(minutes=minutes)
        return LogLine(ts=ts, service="payment", level="error", body=body)

    logs = [line(-50, "took 1 ms"), line(-10, "took 2 ms"), line(2, "took 3 ms")]
    logs += [line(-500, "too old"), line(60, "too new")]
    groups = group_logs(logs, window)
    assert [(g.content, g.count, g.baseline_count) for g in groups] == [
        ("[ERROR] took <n> ms", 2, 1)
    ]


def test_fuse_prefers_items_found_by_both_searches() -> None:
    assert fuse([[1, 2, 3], [4, 2]])[0] == 2
    assert fuse([[1, 2], []]) == [1, 2]
    assert fuse([]) == []


def test_or_query_is_safe_and_short() -> None:
    assert to_or_query("connection refused & !drop; 'x'") == "connection | refused | drop"
    assert to_or_query("?! '") == ""
    assert len(to_or_query(" ".join(f"word{i}" for i in range(99))).split(" | ")) == 30


def test_hash_embedder_is_stable_and_normalized() -> None:
    embedder = HashEmbedder(64)
    one, two, empty = embedder.embed(["connection refused", "Connection REFUSED!", ""])
    assert one == two
    assert math.isclose(sum(v * v for v in one), 1)
    assert math.isclose(sum(v * v for v in empty), 1)


def test_chunks_follow_headings_and_respect_the_limit() -> None:
    body = "intro\n\n## One\ntext\n\n## Two\n" + "\n\n".join(["word " * 30] * 5)
    chunks = chunk_markdown(body, limit=300)
    assert chunks[0] == "intro"
    assert chunks[1].startswith("## One")
    assert len(chunks) > 3
    assert all(len(chunk) <= 310 for chunk in chunks)
