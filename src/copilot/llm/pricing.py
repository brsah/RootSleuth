"""Token prices, used for the cost cap and reports."""

from __future__ import annotations

from dataclasses import dataclass

from copilot.config import ConfigError, Settings
from copilot.llm.base import Usage

PER = 1_000_000


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + usage.cache_read_tokens * self.cache_read
            + usage.cache_write_tokens * self.cache_write
        ) / PER


def _price(input_: float, output: float, cache_read: float | None = None) -> Price:
    return Price(input_, output, cache_read or input_ * 0.1, input_ * 1.25)


# List prices checked 2026-12-24. Override with LLM_PRICE_INPUT and LLM_PRICE_OUTPUT.
PRICES: dict[str, Price] = {
    "claude-opus-5-6": _price(4, 20, 0.20),
    "claude-opus-5-5": _price(4, 20),
    "claude-sonnet-5-6": _price(2, 10, 0.10),
    "claude-sonnet-5-5": _price(2, 10),
    "claude-haiku-5-5": _price(0.10, 0.50),
    "gpt-6-luna": _price(0.10, 0.50),
    "gpt-6.1-terra": _price(1, 5, 0.05),
    "gpt-6.2-sol": _price(2, 10, 0.10),
}


def price_for(settings: Settings, model: str) -> Price:
    if settings.llm_price_input is not None and settings.llm_price_output is not None:
        return _price(settings.llm_price_input, settings.llm_price_output)
    if model in PRICES:
        return PRICES[model]
    raise ConfigError(
        f"No price is known for model {model!r}, so the cost cap can't work. "
        "Set LLM_PRICE_INPUT and LLM_PRICE_OUTPUT (US dollars per million tokens)."
    )
