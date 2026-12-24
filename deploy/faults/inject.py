"""Turn a fault on or off. Run it on the host, next to the demo:

    python3 -m deploy.faults.inject list
    python3 -m deploy.faults.inject start payment-release --demo ~/opentelemetry-demo
    python3 -m deploy.faults.inject stop --demo ~/opentelemetry-demo

Use it only on a demo you run yourself.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deploy.faults.recipes import RECIPES, Recipe

CHANGES = Path(__file__).with_name("changes.json")
COMPOSE_FILES = ("compose.yaml", "compose.full.yaml", "compose.observability.yaml")
COMPOSE = ["docker", "compose", "--env-file", ".env", "--env-file", ".env.override"]
COMPOSE += [part for name in (*COMPOSE_FILES, "compose.extras.yaml") for part in ("-f", name)]
DATABASE = "astronomy-db"
# Holding real connections would use up the container's 80 MB of memory, which is another fault.
LIMIT_CONNECTIONS = (
    "ALTER ROLE astronomy_user CONNECTION LIMIT 1",
    "SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity "
    "WHERE usename = 'astronomy_user'",
)
FREE_CONNECTIONS = ("ALTER ROLE astronomy_user CONNECTION LIMIT -1",)


class Demo:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.flag_file = folder / "src" / "flagd" / "demo.flagd.json"
        if not self.flag_file.is_file():
            raise SystemExit(f"{folder} is not an opentelemetry-demo folder")

    def _run(self, command: list[str], env: dict[str, str] | None = None) -> None:
        subprocess.run(command, cwd=self.folder, env={**os.environ, **(env or {})}, check=True)

    def set_flags(self, flags: dict[str, str]) -> None:
        """Set these flags and turn every other one off. The demo reloads the file by itself."""
        data: dict[str, Any] = json.loads(self.flag_file.read_text(encoding="utf-8"))
        for name in flags:
            if flags[name] not in data["flags"].get(name, {}).get("variants", {}):
                raise SystemExit(f"This demo has no flag {name} with variant {flags[name]}")
        for name, flag in data["flags"].items():
            variant = flags.get(name, "off")
            flag["defaultVariant"] = variant
            if "if" in flag.get("targeting", {}):
                # A rule overrides the default: {"if": [condition, then, else]}.
                flag["targeting"]["if"][1] = variant
        # Write in place: replacing the file would break the container's view of it.
        self.flag_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def recreate(self, service: str, env: dict[str, str] | None = None) -> None:
        self._run([*COMPOSE, "up", "--detach", "--no-deps", "--force-recreate", service], env)

    def run_sql(self, statements: tuple[str, ...]) -> None:
        commands = [part for statement in statements for part in ("-c", statement)]
        self._run(["docker", "exec", DATABASE, "psql", "-U", "postgres", *commands])


def record_change(service: str, kind: str, description: str, at: datetime) -> dict[str, Any]:
    """Add a change to the file that the Topology agent's data comes from."""
    rows = json.loads(CHANGES.read_text(encoding="utf-8")) if CHANGES.is_file() else []
    row = {
        "id": f"c{len(rows) + 1}",
        "kind": kind,
        "service": service,
        "at": at.replace(microsecond=0).isoformat(),
        "version": at.strftime("v%Y.%m.%d-%H%M") if kind == "deployment" else "",
        "description": description,
    }
    CHANGES.write_text(json.dumps([*rows, row], indent=2) + "\n", encoding="utf-8")
    return row


def start(demo: Demo, recipe: Recipe) -> None:
    now = datetime.now(UTC)
    if recipe.flags:
        demo.set_flags(recipe.flags)
    if recipe.env_service:
        demo.recreate(recipe.env_service, recipe.env)
    if recipe.limit_connections:
        demo.run_sql(LIMIT_CONNECTIONS)
    if recipe.change and recipe.service:
        record_change(recipe.service, recipe.change[0], recipe.change[1], now)


def stop(demo: Demo, recipe: Recipe | None = None) -> None:
    """Return to normal. Without a recipe, undo everything that any recipe can do."""
    demo.set_flags({})
    recipes = [recipe] if recipe else list(RECIPES.values())
    services = {r.env_service for r in recipes if r.env_service and (r.env or recipe)}
    for service in sorted(services):
        demo.recreate(service)
    if any(r.limit_connections for r in recipes):
        demo.run_sql(FREE_CONNECTIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a fault on or off")
    parser.add_argument("action", choices=["list", "start", "stop"])
    parser.add_argument("recipe", nargs="?", choices=sorted(RECIPES))
    parser.add_argument("--demo", type=Path, default=Path.home() / "opentelemetry-demo")
    args = parser.parse_args()
    if args.action == "list":
        for name, recipe in RECIPES.items():
            print(f"{name:32}{recipe.fault_type:28}{recipe.service or '-'}")
        return
    demo = Demo(args.demo)
    if args.action == "stop":
        stop(demo, RECIPES.get(args.recipe) if args.recipe else None)
        print("Everything is back to normal")
        return
    if not args.recipe:
        parser.error("choose a recipe, or use 'list' to see them")
    recipe = RECIPES[args.recipe]
    start(demo, recipe)
    print(f"Started {args.recipe}. Wait about {recipe.lead_min} minutes, then send the alert:")
    print(f"  title: {recipe.alert_title}\n  service: {recipe.alert_service}")


if __name__ == "__main__":
    main()
