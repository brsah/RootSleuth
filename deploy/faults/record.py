"""Record scenarios from a running demo. Run it on the host, from the project folder:

    python3 -m deploy.faults.record otel-001 payment-release --split dev
    python3 -m deploy.faults.record --plan plan.csv      # lines of: id,recipe,split

Each scenario needs a quiet baseline first, so one takes about 70 minutes. Run a plan in tmux.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from deploy.faults.inject import CHANGES, Demo, record_change, start, stop
from deploy.faults.recipes import RECIPES, Recipe

ROOT = Path(__file__).resolve().parents[2]
LOOKBACK_MIN, TAIL_MIN, SETTLE_MIN = 30, 5, 3
COMPOSE = ["docker", "compose", "--env-file", ".env"]
COMPOSE += ["-f", "deploy/docker-compose.yml", "-f", "deploy/docker-compose.live.yml"]
COMPOSE += ["run", "--rm", "--no-deps", "api"]
HARMLESS = (
    ("quote", "deployment", "Dependency updates, no functional change"),
    ("currency", "deployment", "Improved log messages"),
    ("ad", "config", "Adjusted dashboard labels"),
    ("fraud-detection", "config", "Raised log retention to 14 days"),
)


def wait_until(moment: datetime, reason: str) -> None:
    seconds = (moment - datetime.now(UTC)).total_seconds()
    if seconds > 0:
        print(f"  {reason} until {moment:%H:%M} UTC", flush=True)
        time.sleep(seconds)


def capture(scenario_id: str, split: str, alert_at: datetime, part: str) -> None:
    command = ["python", "-m", "deploy.faults.capture", scenario_id, split]
    command += [alert_at.isoformat(), part]
    subprocess.run([*COMPOSE, *command], cwd=ROOT, check=True)


def record(demo: Demo, scenario_id: str, recipe: Recipe, split: str) -> None:
    print(f"{scenario_id}: {recipe.fault_type} in {recipe.service or 'nothing'} ({split})")
    folder = ROOT / "scenarios" / split / scenario_id
    if folder.exists():
        raise SystemExit(f"{folder} already exists")
    CHANGES.unlink(missing_ok=True)
    # Quiet time = baseline + the part of the incident window before the fault.
    quiet = SETTLE_MIN + 2 * LOOKBACK_MIN + TAIL_MIN - recipe.lead_min
    fault_at = datetime.now(UTC) + timedelta(minutes=quiet)
    alert_at = fault_at + timedelta(minutes=recipe.lead_min)
    decoy_at = fault_at - timedelta(minutes=random.randint(1, 15))
    wait_until(decoy_at, "Recording normal traffic")
    choices = [row for row in HARMLESS if row[0] != recipe.service]
    record_change(*random.choice(choices), decoy_at)
    wait_until(fault_at, "Recording normal traffic")
    folder.mkdir(parents=True)
    folder.chmod(0o777)  # the container writes here as another user
    # Jaeger keeps few traces, so save the baseline before the fault pushes it out.
    capture(scenario_id, split, alert_at, "baseline")
    try:
        start(demo, recipe)
        wait_until(alert_at + timedelta(minutes=TAIL_MIN, seconds=30), "Recording the fault")
        capture(scenario_id, split, alert_at, "incident")
    finally:
        stop(demo, recipe)
    alert = {
        "title": recipe.alert_title,
        "service": recipe.alert_service,
        "description": "",
        "severity": "critical" if recipe.service else "warning",
        "starts_at": alert_at.isoformat(),
    }
    truth = {
        "service": recipe.service,
        "fault_type": recipe.fault_type,
        "explanation": recipe.explanation,
    }
    changes = json.loads(CHANGES.read_text(encoding="utf-8")) if CHANGES.is_file() else []
    for name, value in (("alert", alert), ("changes", changes), ("truth", truth)):
        (folder / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    capture(scenario_id, split, alert_at, "check")


def read_plan(path: Path) -> list[tuple[str, str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = [(r[0].strip(), r[1].strip(), r[2].strip()) for r in csv.reader(file) if r]
    pairs: dict[tuple[str | None, str], str] = {}
    for _, name, split in rows:
        if name not in RECIPES or split not in ("dev", "holdout"):
            raise SystemExit(f"Bad line in {path}: {name}, {split}")
        recipe = RECIPES[name]
        if recipe.service and pairs.setdefault((recipe.service, recipe.fault_type), split) != split:
            raise SystemExit(f"{name} is in both dev and holdout, which SPEC.md does not allow")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Record scenarios from a running demo")
    parser.add_argument("id", nargs="?", help="for example otel-001")
    parser.add_argument("recipe", nargs="?", choices=sorted(RECIPES))
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--demo", type=Path, default=Path.home() / "opentelemetry-demo")
    args = parser.parse_args()
    if args.plan:
        plan = read_plan(args.plan)
    elif args.id and args.recipe:
        plan = [(args.id, args.recipe, args.split)]
    else:
        parser.error("give an id and a recipe, or --plan")
    demo = Demo(args.demo)
    for scenario_id, name, split in plan:
        record(demo, scenario_id, RECIPES[name], split)
    print(f"Recorded {len(plan)} scenarios")


if __name__ == "__main__":
    main()
