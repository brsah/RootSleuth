"""Run the benchmark: `python -m evals.run --setup multi --split dev`.

Paid runs show an estimate and ask before they start. Use `--yes` to skip the question.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from copilot.config import ROOT, Settings, load_dotenv
from copilot.llm import LLMError, create_llm
from copilot.obs import setup_logging
from copilot.scenarios.leakage import find_leaks
from copilot.scenarios.loader import SPLITS, find_scenario, list_scenarios, load_alert, load_changes
from copilot.services import Services
from copilot.state import Outcome, Setup
from evals.baselines import RULES, blame, most_common_fault
from evals.judge import Claim, judge_report
from evals.report import to_markdown
from evals.scoring import Result, grade
from evals.truth import load_truth

# A first guess. It is replaced by the measured mean once results exist.
GUESS_USD_PER_RUN = 0.5


def run_rules(root: Path, names: Sequence[tuple[str, str]]) -> list[Result]:
    dev = [load_truth(find_scenario(root, name)) for name in list_scenarios(root, "dev")]
    default = most_common_fault(dev)
    results = []
    for split, name in names:
        folder = find_scenario(root, name)
        truth = load_truth(folder)
        alert, changes = load_alert(folder), load_changes(folder / "changes.json")
        for rule in RULES:
            guess = blame(rule, alert, changes, default)
            top1, top3, answers = grade(Outcome.ROOT_CAUSE_FOUND, [guess], truth)
            results.append(
                Result(
                    scenario=name,
                    split=split,
                    setup=rule,
                    outcome=Outcome.ROOT_CAUSE_FOUND,
                    answers=answers,
                    truth=truth,
                    top1=top1,
                    top3=top3,
                )
            )
    return results


async def run_one(
    services: Services, judge: Any, split: str, name: str, setup: Setup, repeat: int
) -> tuple[Result, list[Claim]]:
    folder = find_scenario(services.settings.scenarios_dir, name)
    truth = load_truth(folder)
    run_id = f"{name}-{setup.value}-{repeat}"
    base: dict[str, Any] = {
        "scenario": name,
        "split": split,
        "setup": setup.value,
        "repeat": repeat,
        "truth": truth,
    }
    try:
        context = await asyncio.to_thread(services.scenario_context, name)
        report = await services.run(run_id, load_alert(folder), context, setup)
    except Exception as exc:
        failed = Result(
            **base,
            outcome=Outcome.INCONCLUSIVE,
            answers=[],
            top1=False,
            top3=False,
            error=f"{type(exc).__name__}: {exc}"[:300],
        )
        return failed, []
    error = None
    try:
        claims, judge_cost = await judge_report(judge, services.settings, run_id, report)
    except LLMError as exc:
        claims, judge_cost, error = [], 0.0, f"judge: {exc}"
    top1, top3, answers = grade(report.outcome, report.hypotheses, truth)
    result = Result(
        **base,
        outcome=report.outcome,
        answers=answers,
        top1=top1,
        top3=top3,
        claims=len(claims),
        claims_supported=sum(claim.supported for claim in claims),
        seconds=report.stats.duration_s,
        cost=report.stats.cost,
        judge_cost=judge_cost,
        tokens=report.stats.tokens_used,
        partial=report.partial,
        error=error,
    )
    return result, claims


async def run_setups(
    services: Services,
    names: Sequence[tuple[str, str]],
    setups: Sequence[Setup],
    repeats: int,
    concurrency: int,
) -> tuple[list[Result], list[Claim]]:
    # Accepted results never enter the benchmark: start from the hand-written set.
    services.reset_past_incidents()
    for number, (_, name) in enumerate(names, start=1):
        services.ingest_scenario(name)
        print(f"\rLoaded {number} of {len(names)} scenarios", end="", flush=True)
    print()
    judge = create_llm(services.settings, services.settings.llm_judge_model)
    limit = asyncio.Semaphore(concurrency)
    jobs = [
        (split, name, setup, repeat)
        for repeat in range(repeats)
        for split, name in names
        for setup in setups
    ]
    done = 0

    async def guarded(job: tuple[str, str, Setup, int]) -> tuple[Result, list[Claim]]:
        nonlocal done
        async with limit:
            result = await run_one(services, judge, *job)
        done += 1
        print(f"\rFinished {done} of {len(jobs)} runs", end="", flush=True)
        return result

    finished = await asyncio.gather(*(guarded(job) for job in jobs))
    print()
    return [r for r, _ in finished], [claim for _, claims in finished for claim in claims]


def confirm_cost(settings: Settings, runs: int, results_dir: Path) -> bool:
    """Ask before spending money. Uses the mean cost of the last run with this model."""
    per_run = GUESS_USD_PER_RUN
    source = "a rough guess, no earlier results"
    for path in sorted(results_dir.glob("*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        costs = [r["cost"] + r["judge_cost"] for r in data["results"] if r["cost"] > 0]
        if data["meta"]["model"] == settings.llm_model and costs:
            per_run, source = sum(costs) / len(costs), f"measured in {path.name}"
            break
    print(f"{runs} investigations with {settings.llm_model}.")
    print(f"Estimated cost: ${runs * per_run:.2f} (${per_run:.3f} each, {source}).")
    print(f"The cap allows at most ${runs * settings.max_cost_usd:.2f}, plus the judge.")
    return input("Continue? [y/N] ").strip().lower() in ("y", "yes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the benchmark")
    parser.add_argument("--setup", nargs="+", type=Setup, choices=list(Setup), default=[])
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="dev")
    parser.add_argument("--source", choices=["syn", "otel", "all"], default="all")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int, help="only the first N scenarios of each split")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--rules-only", action="store_true", help="score only the simple rules")
    parser.add_argument("--yes", action="store_true", help="skip the cost question")
    parser.add_argument("--out", type=Path, default=ROOT / "evals" / "results")
    args = parser.parse_args()
    load_dotenv()
    settings = Settings.from_env()
    setup_logging("WARNING")
    args.out.mkdir(parents=True, exist_ok=True)

    root = settings.scenarios_dir
    splits = SPLITS if args.split == "all" else (args.split,)
    prefix = "" if args.source == "all" else f"{args.source}-"
    names = [
        (split, name)
        for split in splits
        for name in [n for n in list_scenarios(root, split) if n.startswith(prefix)][: args.limit]
    ]
    if not names:
        sys.exit("No scenarios found. Run `make scenarios` first.")
    leaks = {name: found for _, name in names if (found := find_leaks(find_scenario(root, name)))}
    if leaks:
        sys.exit(f"These scenarios leak their answers: {leaks}")

    setups = [] if args.rules_only else (args.setup or list(Setup))
    runs = len(names) * len(setups) * args.repeat
    paid = settings.llm_provider not in ("offline", "ollama") and runs > 0
    if paid and not args.yes and not confirm_cost(settings, runs, args.out):
        sys.exit("Stopped. Nothing was spent.")

    results = run_rules(root, names)
    claims: list[Claim] = []
    if setups:
        services = Services(settings)
        try:
            graded, claims = asyncio.run(
                run_setups(services, names, setups, args.repeat, args.concurrency)
            )
            results += graded
        finally:
            services.close()

    now = datetime.now(UTC)
    model = settings.llm_model if settings.llm_provider != "offline" else "offline-rules"
    meta = {
        "model": model if setups else "none",
        "judge": settings.llm_judge_model if settings.llm_provider != "offline" else model,
        "prompts": settings.prompt_version,
        "date": now.date().isoformat(),
        "repeats": args.repeat,
    }
    stem = args.out / now.strftime("%Y%m%d-%H%M%S")
    data = {
        "meta": meta,
        "results": [r.model_dump(mode="json") for r in results],
        "claims": [c.model_dump(mode="json") for c in claims],
    }
    stem.with_suffix(".json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    text = to_markdown(results, meta)
    stem.with_suffix(".md").write_text(text, encoding="utf-8")
    print(f"\n{text}\nSaved to {stem}.json and .md")


if __name__ == "__main__":
    main()
