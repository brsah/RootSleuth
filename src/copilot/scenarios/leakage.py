"""Keep the answers out of the telemetry (SPEC.md section 4, "Scenario rules")."""

from __future__ import annotations

import re
from pathlib import Path

# Failure switches in the OpenTelemetry Demo, release 3.2.0.
FAILURE_SWITCHES = (
    "adFailure",
    "adHighCpu",
    "adManualGc",
    "aiRunawayAgent",
    "aiSlowResponse",
    "cartFailure",
    "cartMetricCardinalityOverflow",
    "emailMemoryLeak",
    "emitRawPii",
    "failedReadinessProbe",
    "imageSlowLoad",
    "intlShippingSlowdown",
    "kafkaConsumerDead",
    "kafkaQueueProblems",
    "loadGeneratorFloodHomepage",
    "paymentFailure",
    "paymentUnreachable",
    "productCatalogFailure",
    "productCatalogLockContention",
    "recommendationCacheFailure",
    "valkeyMemoryPressure",
    "webInteractionSlowdown",
)
_OTHER_MARKERS = (
    r"flagd",
    r"feature[_ .-]?flag",
    r"fault[_ .-]?inject\w*",
    r"chaos",
    r"truth\.json",
    # Our own labels, as written in the answers.
    r"bad_deployment",
    r"memory_leak",
    r"dependency_timeout",
    r"connection_pool_exhaustion",
)
MARKERS = re.compile("|".join((*FAILURE_SWITCHES, *_OTHER_MARKERS)), re.IGNORECASE)
CHECKED_FILES = ("alert.json", "changes.json", "logs.jsonl", "traces.jsonl")


def leaks_answer(text: str) -> bool:
    return MARKERS.search(text) is not None


def find_leaks(folder: Path) -> list[str]:
    """Return `file:line: marker` for each marker still in a scenario."""
    leaks = []
    for name in CHECKED_FILES:
        path = folder / name
        if not path.is_file():
            leaks.append(f"{name}: file is missing")
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if match := MARKERS.search(line):
                leaks.append(f"{name}:{number}: {match.group()}")
    return leaks
