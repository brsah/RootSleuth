"""Scores and confidence intervals (SPEC.md section 8)."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence

from pydantic import BaseModel

from copilot.state import FaultType, Hypothesis, Outcome
from evals.truth import Truth

Z95 = 1.959964


class Result(BaseModel):
    """One scored run."""

    scenario: str
    split: str
    setup: str
    repeat: int = 0
    outcome: Outcome
    answers: list[tuple[str | None, FaultType, float]]
    truth: Truth
    top1: bool
    top3: bool
    claims: int = 0
    claims_supported: int = 0
    seconds: float = 0
    cost: float = 0
    judge_cost: float = 0
    tokens: int = 0
    partial: bool = False
    error: str | None = None

    @property
    def confidence(self) -> float:
        """The confidence to calibrate: that of the first answer, or none for "inconclusive"."""
        return self.answers[0][2] if self.answers else 0.0


def is_correct(answer: tuple[str | None, FaultType, float], truth: Truth) -> bool:
    return answer[0] == truth.service and answer[1] == truth.fault_type


def grade(
    outcome: Outcome, hypotheses: Sequence[Hypothesis], truth: Truth
) -> tuple[bool, bool, list[tuple[str | None, FaultType, float]]]:
    """Return (top-1 correct, top-3 correct, answers). "Inconclusive" is always wrong."""
    if truth.fault_type == FaultType.NONE:
        correct = outcome == Outcome.NO_FAULT_FOUND
        return correct, correct, [(h.service, h.fault_type, h.confidence) for h in hypotheses[:3]]
    answers: list[tuple[str | None, FaultType, float]] = [
        (h.service, h.fault_type, h.confidence) for h in hypotheses[:3]
    ]
    if outcome != Outcome.ROOT_CAUSE_FOUND:
        return False, False, answers
    hits = [is_correct(answer, truth) for answer in answers]
    return bool(hits) and hits[0], any(hits), answers


def wilson(successes: int, total: int) -> tuple[float, float]:
    """95% interval for a share of independent cases."""
    if total == 0:
        return (0.0, 1.0)
    p, z2 = successes / total, Z95**2
    centre = p + z2 / (2 * total)
    margin = Z95 * math.sqrt(p * (1 - p) / total + z2 / (4 * total**2))
    scale = 1 + z2 / total
    return (max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale))


def bootstrap(per_scenario: Sequence[float], rounds: int = 4000) -> tuple[float, float]:
    """95% interval when scenarios have repeats. Resamples whole scenarios, not single runs."""
    if len(set(per_scenario)) <= 1:
        # Resampling identical values would give a false interval of zero width.
        return wilson(round(sum(per_scenario)), len(per_scenario))
    rng = random.Random(0)
    means = sorted(
        statistics.fmean(rng.choices(per_scenario, k=len(per_scenario))) for _ in range(rounds)
    )
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


class Score(BaseModel):
    share: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.share:.0%} ({self.low:.0%} to {self.high:.0%})"


def share(results: Sequence[Result], field: str) -> Score:
    groups: dict[str, list[bool]] = defaultdict(list)
    for result in results:
        groups[result.scenario].append(bool(getattr(result, field)))
    means = [statistics.fmean(values) for values in groups.values()]
    if all(len(values) == 1 for values in groups.values()):
        low, high = wilson(round(sum(means)), len(means))
    else:
        low, high = bootstrap(means)
    return Score(share=statistics.fmean(means) if means else 0.0, low=low, high=high)


class Summary(BaseModel):
    setup: str
    split: str
    scenarios: int
    runs: int
    top1: Score
    top3: Score
    claim_support: float | None
    median_seconds: float
    mean_cost: float
    brier: float | None
    inconclusive: float
    errors: int


def summarize(results: Sequence[Result]) -> Summary:
    """Summarize runs that share one setup and split."""
    claims = sum(r.claims for r in results)
    confident = [r for r in results if r.answers]
    brier = statistics.fmean((r.confidence - r.top1) ** 2 for r in confident) if confident else None
    return Summary(
        setup=results[0].setup,
        split=results[0].split,
        scenarios=len({r.scenario for r in results}),
        runs=len(results),
        top1=share(results, "top1"),
        top3=share(results, "top3"),
        claim_support=sum(r.claims_supported for r in results) / claims if claims else None,
        median_seconds=statistics.median(r.seconds for r in results),
        mean_cost=statistics.fmean(r.cost for r in results),
        brier=brier,
        inconclusive=statistics.fmean(r.outcome == Outcome.INCONCLUSIVE for r in results),
        errors=sum(r.error is not None for r in results),
    )


class Comparison(BaseModel):
    """How two setups did on the same scenarios."""

    first: str
    second: str
    first_only: int
    second_only: int
    p_value: float


def compare(first: Sequence[Result], second: Sequence[Result]) -> Comparison:
    """Paired comparison of top-1. Uses the exact sign test on scenarios where they differ."""

    def rates(results: Sequence[Result]) -> dict[str, float]:
        groups: dict[str, list[bool]] = defaultdict(list)
        for result in results:
            groups[result.scenario].append(result.top1)
        return {name: statistics.fmean(values) for name, values in groups.items()}

    left, right = rates(first), rates(second)
    shared = left.keys() & right.keys()
    wins = sum(left[name] > right[name] for name in shared)
    losses = sum(left[name] < right[name] for name in shared)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n if n else 1.0
    return Comparison(
        first=first[0].setup,
        second=second[0].setup,
        first_only=wins,
        second_only=losses,
        p_value=min(1.0, 2 * tail),
    )
