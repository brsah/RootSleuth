"""Settings, read once from environment variables. See `.env.example`."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr

ROOT = Path(__file__).resolve().parents[2]


# Used for settings that are not set. Models on a CPU need far more time than hosted ones.
PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {"llm_model": "gpt-6-luna"},
    "ollama": {
        "llm_model": "qwen3:4b-instruct",
        "llm_max_output_tokens": "2048",
        "llm_timeout_s": "900",
        "max_seconds": "2700",
    },
}
EMBEDDING_MODELS = {"openai": "text-embedding-3-small"}


class ConfigError(RuntimeError):
    """A setting is missing or invalid."""


class Settings(BaseModel):
    """Every field can be set with the upper-case environment variable of the same name."""

    # LLM
    llm_provider: Literal["anthropic", "openai", "ollama", "openai_compatible", "offline"] = (
        "anthropic"
    )
    llm_model: str = "claude-opus-5-6"
    llm_judge_model: str = "claude-opus-5-6"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    llm_max_output_tokens: int = Field(default=16000, gt=0)
    llm_timeout_s: float = Field(default=45, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_fallbacks: bool = True
    llm_thinking: bool = False  # open models only
    openai_api_key: SecretStr = SecretStr("")  # also used for embeddings
    openai_url: str = "https://api.openai.com/v1"
    ollama_url: str = "http://localhost:11434"
    llm_base_url: str = ""  # openai_compatible only
    llm_api_key: SecretStr = SecretStr("")
    llm_price_input: float | None = None
    llm_price_output: float | None = None

    # Embeddings
    embedding_provider: Literal["fastembed", "openai", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, gt=0)

    # Databases
    database_url: str = "postgresql+psycopg://copilot:copilot@localhost:5432/copilot"
    database_ro_url: str = "postgresql+psycopg://copilot_ro:copilot_ro@localhost:5432/copilot"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("copilot-password")
    db_timeout_s: float = Field(default=5, gt=0)

    # Live telemetry
    prometheus_url: str = "http://localhost:9090"
    jaeger_url: str = "http://localhost:16686/jaeger/ui"
    opensearch_url: str = "http://localhost:9200"
    changes_file: Path = ROOT / "deploy" / "faults" / "changes.json"

    # Caps per incident
    max_steps: int = Field(default=12, gt=0)
    max_revisions: int = Field(default=2, ge=0)
    max_tokens_per_incident: int = Field(default=400_000, gt=0)
    max_cost_usd: float = Field(default=2.0, gt=0)
    max_seconds: float = Field(default=180, gt=0)
    confidence_threshold: float = Field(default=0.5, ge=0, le=1)
    max_concurrent_incidents: int = Field(default=2, gt=0)

    # Investigations per 24 hours on a public page. Above 0, visitors can only run saved
    # scenarios: no live alerts and no reviews.
    demo_daily_limit: int = Field(default=0, ge=0)

    # Time window around the alert, in minutes
    lookback_min: int = Field(default=30, gt=0)
    tail_min: int = Field(default=5, ge=0)

    # Files
    prompt_version: str = Field(default="v1", pattern=r"^[A-Za-z0-9_-]+$")
    prompts_dir: Path = ROOT / "prompts"
    scenarios_dir: Path = ROOT / "scenarios"
    seed_dir: Path = ROOT / "seed"
    system: str = "otel-demo"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if env is None else env
        values = {
            name: source[name.upper()] for name in cls.model_fields if source.get(name.upper())
        }
        provider = values.get("llm_provider", "anthropic")
        values = {**PROVIDER_DEFAULTS.get(provider, {}), **values}
        if model := EMBEDDING_MODELS.get(values.get("embedding_provider", "")):
            values.setdefault("embedding_model", model)
        if provider in ("openai", "ollama", "openai_compatible"):
            if "llm_model" not in values:
                raise ConfigError(f"LLM_PROVIDER={provider} needs LLM_MODEL")
            values.setdefault("llm_judge_model", values["llm_model"])
        try:
            return cls.model_validate(values)
        except ValueError as exc:
            raise ConfigError(f"Invalid settings: {exc}") from exc


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load `.env` for local runs. Variables that are already set win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
