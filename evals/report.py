"""Write results as JSON and Markdown."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from typing import Any

from evals.baselines import RULES
from evals.scoring import Result, compare, summarize


def group(results: Sequence[Result]) -> dict[tuple[str, str], list[Result]]:
    groups: dict[tuple[str, str], list[Result]] = defaultdict(list)
    for result in results:
        groups[result.split, result.setup].append(result)
    return dict(groups)


def to_markdown(results: Sequence[Result], meta: dict[str, Any]) -> str:
    lines = [
        "# Evaluation results",
        "",
        f"Model: {meta['model']}. Prompts: {meta['prompts']}. Date: {meta['date']}.",
        "",
    ]
    if meta["model"] == "offline-rules":
        lines += [
            "**These runs used the offline rules, not an LLM. They only show that the system "
            "works from end to end.**",
            "",
        ]
    if any(result.scenario.startswith("syn-") for result in results):
        lines += [
            "**The scenarios include simulated data (`syn-`). Do not present these scores as "
            "results on real failures.**",
            "",
        ]
    groups = group(results)
    for split in dict.fromkeys(split for split, _ in groups):
        lines += [
            f"## {split.capitalize()}",
            "",
            "| Setup | Scenarios | Runs | Top-1 (95% interval) | Top-3 (95% interval) "
            "| Claims supported | Median time | Mean cost | Brier | Inconclusive | Errors |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        setups = {setup: runs for (part, setup), runs in groups.items() if part == split}
        for setup, runs in setups.items():
            s = summarize(runs)
            rule = setup in RULES
            support = "n/a" if s.claim_support is None else f"{s.claim_support:.0%}"
            brier = "n/a" if s.brier is None or rule else f"{s.brier:.2f}"
            timing = "n/a" if rule else f"{s.median_seconds:.0f} s"
            cost = "n/a" if rule else f"${s.mean_cost:.4f}"
            lines.append(
                f"| {setup} | {s.scenarios} | {s.runs} | {s.top1} | {s.top3} | {support} "
                f"| {timing} | {cost} | {brier} | {s.inconclusive:.0%} | {s.errors} |"
            )
        lines.append("")
        pairs = list(combinations(setups.values(), 2))
        if pairs:
            lines += [
                "Top-1 on the same scenarios:",
                "",
                "| Setups | First better | Second better | p-value |",
                "|---|---|---|---|",
            ]
            for first, second in pairs:
                c = compare(first, second)
                lines.append(
                    f"| {c.first} vs {c.second} | {c.first_only} | {c.second_only} "
                    f"| {c.p_value:.2f} |"
                )
            lines.append("")
    return "\n".join(lines)
