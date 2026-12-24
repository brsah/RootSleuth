"""Docker files. They are checked as text, because Docker is not needed for unit tests."""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from copilot.config import ROOT

DEPLOY = ROOT / "deploy"


def compose(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((DEPLOY / name).read_text(encoding="utf-8"))
    return data


def test_ports_are_only_open_on_localhost() -> None:
    ports = [
        p for s in compose("docker-compose.yml")["services"].values() for p in s.get("ports", [])
    ]
    assert len(ports) == 5
    assert all(port.startswith("127.0.0.1:") for port in ports)


def test_memory_limits_add_up_to_the_size_in_the_readme() -> None:
    units = {"m": 1, "g": 1024}
    services = compose("docker-compose.yml")["services"]
    limits = [s["mem_limit"] for name, s in services.items() if name != "ollama"]
    assert sum(int(limit[:-1]) * units[limit[-1]] for limit in limits) == 4096
    assert "| RootSleuth | 4 GB |" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_only_the_web_page_goes_public_and_with_limits() -> None:
    services = compose("docker-compose.public.yml")["services"]
    assert {name for name, service in services.items() if "ports" in service} == {"caddy"}
    command = services["caddy"]["command"]
    assert command[command.index("--to") + 1] == "ui:8501"
    assert services["api"]["environment"]["DEMO_DAILY_LIMIT"] == "${DEMO_DAILY_LIMIT:-20}"
    assert services["api"]["environment"]["MAX_COST_USD"] <= 0.05
    # `make` adds the limits together with the public address, never one without the other.
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "$(if $(DOMAIN),-f deploy/docker-compose.public.yml)" in makefile


@pytest.mark.parametrize("file", ["docker-compose.yml", "docker-compose.public.yml"])
def test_images_have_fixed_versions(file: str) -> None:
    for name, service in compose(file)["services"].items():
        if "image" in service and "build" not in service:
            assert ":" in service["image"], name
            assert "latest" not in service["image"], name


def test_ollama_is_optional_and_can_hold_our_prompts() -> None:
    from copilot.llm.ollama import MIN_CONTEXT

    service = compose("docker-compose.yml")["services"]["ollama"]
    assert service["profiles"] == ["ollama"]
    assert service["environment"]["OLLAMA_CONTEXT_LENGTH"] >= MIN_CONTEXT
    assert "ports" not in service  # Ollama has no login


def test_the_web_page_gets_no_secrets() -> None:
    page = compose("docker-compose.yml")["services"]["ui"]
    assert page["env_file"] == []
    assert set(page["environment"]) == {"API_URL"}


@pytest.mark.parametrize("path", ["migrations", "prompts", "seed", "evals", "deploy", "src"])
def test_the_image_contains_everything_the_app_reads(path: str) -> None:
    assert f"COPY {path} " in (DEPLOY / "Dockerfile").read_text(encoding="utf-8")


def test_secrets_and_answers_stay_out_of_the_image() -> None:
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {".env", ".git", "scenarios"} <= set(ignored)


def test_shell_scripts_use_unix_line_endings() -> None:
    for path in [*DEPLOY.rglob("*.sh"), ROOT / "Makefile", DEPLOY / "Dockerfile"]:
        assert b"\r" not in path.read_bytes(), path
