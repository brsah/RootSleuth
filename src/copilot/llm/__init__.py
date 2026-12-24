"""LLM access. Agents depend on `LLM`, never on a provider SDK."""

from __future__ import annotations

from copilot.config import Settings
from copilot.llm.base import LLM, LLMError, LLMReply, ToolCall, Usage

__all__ = ["LLM", "LLMError", "LLMReply", "ToolCall", "Usage", "create_llm"]


def create_llm(settings: Settings, model: str | None = None) -> LLM:
    if settings.llm_provider == "offline":
        from copilot.llm.offline import OfflineLLM

        return OfflineLLM()
    if settings.llm_provider in ("ollama", "openai_compatible"):
        from copilot.llm.openai_compatible import OpenAICompatibleLLM

        return OpenAICompatibleLLM(settings, model=model)
    if settings.llm_provider == "openai":
        from copilot.llm.openai import OpenAILLM

        return OpenAILLM(settings, model=model)
    from copilot.llm.anthropic import AnthropicLLM

    return AnthropicLLM(settings, model=model)
