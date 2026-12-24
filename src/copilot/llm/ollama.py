"""Ollama setup: download the model and check that it can hold our prompts."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx

from copilot.config import Settings

# Longer conversations would be cut off without an error.
MIN_CONTEXT = 16_000


def _client(settings: Settings, transport: httpx.BaseTransport | None) -> httpx.Client:
    timeout = httpx.Timeout(settings.llm_timeout_s, connect=10)
    return httpx.Client(base_url=settings.ollama_url, timeout=timeout, transport=transport)


def pull(
    settings: Settings,
    show: Callable[[str], None] = print,
    transport: httpx.BaseTransport | None = None,
) -> None:
    """Download the models from the settings. A model that is already there is only checked."""
    with _client(settings, transport) as client:
        for model in dict.fromkeys((settings.llm_model, settings.llm_judge_model)):
            shown = ""
            with client.stream("POST", "/api/pull", json={"model": model}) as response:
                if response.is_error:
                    response.read()
                    raise RuntimeError(f"Ollama could not download {model}: {response.text[:200]}")
                for line in response.iter_lines():
                    update = json.loads(line)
                    if "error" in update:
                        raise RuntimeError(f"Ollama could not download {model}: {update['error']}")
                    text = str(update.get("status", ""))
                    if update.get("total"):
                        text += f" {update.get('completed', 0) * 10 // update['total'] * 10}%"
                    if text != shown:
                        show(f"{model}: {text}")
                        shown = text


def check(settings: Settings, transport: httpx.BaseTransport | None = None) -> str:
    """Load the model and return a short description. Raises if it can't be used."""
    model = settings.llm_model
    with _client(settings, transport) as client:
        response = client.post("/api/generate", json={"model": model})
        if response.status_code == 404:
            raise RuntimeError(f"model {model} is missing, run `make model`")
        response.raise_for_status()
        loaded = client.get("/api/ps").raise_for_status().json()["models"]
    context = next((m.get("context_length", 0) for m in loaded if m["name"] == model), 0)
    if context < MIN_CONTEXT:
        raise RuntimeError(
            f"{model} has a context of {context} tokens, but {MIN_CONTEXT} are needed. "
            "Start Ollama with OLLAMA_CONTEXT_LENGTH=16384."
        )
    return f"{model} on Ollama, {context} tokens of context"
