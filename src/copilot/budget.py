"""Hard caps per incident (SPEC.md section 6)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from copilot.config import Settings
from copilot.state import CapName


class CapReached(RuntimeError):
    def __init__(self, cap: CapName) -> None:
        super().__init__(f"{cap} cap reached")
        self.cap: CapName = cap


@dataclass
class Budget:
    """Shared by every agent working on one incident."""

    max_steps: int
    max_tokens: int
    max_cost: float
    max_seconds: float
    clock: Callable[[], float] = time.monotonic
    steps: int = 0
    tokens: int = 0
    cost: float = 0.0
    started: float = field(init=False)

    def __post_init__(self) -> None:
        self.started = self.clock()

    @classmethod
    def from_settings(cls, settings: Settings) -> Budget:
        return cls(
            max_steps=settings.max_steps,
            max_tokens=settings.max_tokens_per_incident,
            max_cost=settings.max_cost_usd,
            max_seconds=settings.max_seconds,
        )

    @property
    def elapsed(self) -> float:
        return self.clock() - self.started

    @property
    def seconds_left(self) -> float:
        return max(0.0, self.max_seconds - self.elapsed)

    @property
    def steps_left(self) -> int:
        return max(0, self.max_steps - self.steps)

    def start_step(self) -> None:
        self.check()
        if self.steps >= self.max_steps:
            raise CapReached("steps")
        self.steps += 1

    def add(self, tokens: int, cost: float) -> None:
        self.tokens += tokens
        self.cost += cost

    def check(self) -> None:
        """Raise if any cap is already used up. Call before each LLM request."""
        if self.elapsed >= self.max_seconds:
            raise CapReached("time")
        if self.tokens >= self.max_tokens:
            raise CapReached("tokens")
        if self.cost >= self.max_cost:
            raise CapReached("cost")

    def nearly_spent(self, share: float = 0.65) -> bool:
        """True when it is time to stop investigating and write the answer."""
        return (
            self.elapsed >= share * self.max_seconds
            or self.tokens >= share * self.max_tokens
            or self.cost >= share * self.max_cost
        )
