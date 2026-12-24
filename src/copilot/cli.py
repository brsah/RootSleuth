"""Command line: `python -m copilot.cli seed | investigate | pull-model`."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from copilot.config import Settings, load_dotenv
from copilot.llm import ollama
from copilot.obs import setup_logging
from copilot.scenarios.loader import SPLITS, list_scenarios
from copilot.services import Services
from copilot.state import Report, Setup


def seed(services: Services, only: list[str]) -> None:
    services.seed()
    print("Loaded topology, runbooks and past incidents")
    root = services.settings.scenarios_dir
    names = only or [name for split in SPLITS for name in list_scenarios(root, split)]
    for number, name in enumerate(names, start=1):
        services.ingest_scenario(name)
        print(f"\rLoaded {number} of {len(names)} scenarios", end="", flush=True)
    print()


def render(report: Report) -> str:
    lines = [f"Outcome: {report.outcome.value}", report.summary]
    for number, h in enumerate(report.hypotheses, start=1):
        lines += [
            "",
            f"{number}. {h.service}: {h.fault_type.value} ({h.confidence:.0%})",
            f"   {h.cause}",
            f"   Evidence: {', '.join(h.evidence_ids)}",
            f"   Next step: {h.next_step}",
        ]
    if report.evidence:
        lines += ["", "Evidence:"]
        lines += [f"  [{item.id}] {item.summary}" for item in report.evidence]
    lines += [f"Gap: {gap.source}: {gap.message}" for gap in report.gaps]
    s = report.stats
    lines += [
        "",
        f"{s.step_count} steps, {s.tokens_used} tokens, ${s.cost:.4f}, {s.duration_s:.1f} s "
        f"({report.llm})",
    ]
    return "\n".join(lines)


def _show(event: str, data: dict[str, Any]) -> None:
    detail = data.get("agent") or data.get("plan") or data.get("message") or ""
    print(f"  {event}: {detail}")


async def investigate(services: Services, scenario: str, setup: Setup) -> None:
    alert = services.scenario_alert(scenario)
    print(f"Alert: {alert.title}")
    context = services.scenario_context(scenario)
    report = await services.run(scenario, alert, context, setup, emit=_show)
    print(f"\n{render(report)}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="copilot")
    commands = parser.add_subparsers(dest="command", required=True)
    seed_parser = commands.add_parser("seed", help="load graph and vector data")
    seed_parser.add_argument("scenarios", nargs="*", help="only these scenarios")
    run_parser = commands.add_parser("investigate", help="replay one scenario")
    run_parser.add_argument("scenario")
    run_parser.add_argument("--setup", type=Setup, choices=list(Setup), default=Setup.MULTI)
    commands.add_parser("pull-model", help="download the Ollama model")
    args = parser.parse_args()
    load_dotenv()
    settings = Settings.from_env()
    setup_logging("WARNING")
    if args.command == "pull-model":
        if settings.llm_provider == "ollama":
            ollama.pull(settings)
        else:
            print(f"Nothing to download for LLM_PROVIDER={settings.llm_provider}")
        return
    services = Services(settings)
    try:
        if args.command == "seed":
            seed(services, args.scenarios)
        else:
            asyncio.run(investigate(services, args.scenario, args.setup))
    finally:
        services.close()


if __name__ == "__main__":
    main()
