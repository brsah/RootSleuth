"""Text embeddings. The model comes from environment variables."""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Sequence
from functools import lru_cache
from threading import Lock
from typing import Any, Protocol

import httpx

from copilot.config import ConfigError, Settings
from copilot.llm.http import MAX_WAIT_S, can_retry, retry_after
from copilot.llm.openai import auth


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Hashes words into a fixed-size vector. Needs no download; used in tests."""

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest[:4]) % self.dim] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            vector[0] = norm = 1.0
        return [v / norm for v in vector]


class FastEmbedder:
    """Runs a small model on the local CPU. Downloads it on first use."""

    def __init__(self, model: str, dim: int) -> None:
        self.dim = dim
        self._name = model
        self._model: Any = None
        self._lock = Lock()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(self._name)
            vectors = [[float(v) for v in vector] for vector in self._model.embed(list(texts))]
        if vectors and len(vectors[0]) != self.dim:
            raise ConfigError(
                f"{self._name} returns {len(vectors[0])} values but EMBEDDING_DIM is {self.dim}"
            )
        return vectors


class OpenAIEmbedder:
    """Asks OpenAI for vectors of the size that the database uses."""

    BATCH = 256
    MAX_CHARS = 8000  # stays below the model's limit of 8192 tokens

    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        backoff_s: float = 1.0,
    ) -> None:
        self.dim = settings.embedding_dim
        self._model = settings.embedding_model
        self._attempts = settings.llm_max_retries + 1
        self._backoff_s = backoff_s
        self._http = httpx.Client(
            base_url=settings.openai_url, headers=auth(settings), timeout=30, transport=transport
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            # The API refuses empty text.
            batch = [text[: self.MAX_CHARS] or " " for text in texts[start : start + self.BATCH]]
            vectors += self._send(batch)
        return vectors

    def _send(self, batch: list[str]) -> list[list[float]]:
        body = {"model": self._model, "input": batch, "dimensions": self.dim}
        for attempt in range(1, self._attempts + 1):
            wait = self._backoff_s * 2**attempt
            try:
                response = self._http.post("/embeddings", json=body)
            except httpx.TransportError:
                if attempt == self._attempts:
                    raise
            else:
                if response.is_success:
                    rows = sorted(response.json()["data"], key=lambda row: row["index"])
                    return [row["embedding"] for row in rows]
                if attempt == self._attempts or not can_retry(response):
                    response.raise_for_status()
                wait = max(wait, retry_after(response))
            time.sleep(min(wait, MAX_WAIT_S))
        raise AssertionError("unreachable")


@lru_cache(maxsize=4)
def _cached(provider: str, model: str, dim: int) -> Embedder:
    return HashEmbedder(dim) if provider == "hash" else FastEmbedder(model, dim)


def create_embedder(settings: Settings) -> Embedder:
    """Return one shared embedder, so the model is loaded once."""
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings)
    return _cached(settings.embedding_provider, settings.embedding_model, settings.embedding_dim)
