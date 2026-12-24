"""Claude through the official Anthropic SDK."""

from __future__ import annotations

from typing import Any

import anthropic
from pydantic import BaseModel, ValidationError

from copilot.config import Settings
from copilot.llm.base import LLMError, LLMReply, ToolCall, Usage
from copilot.llm.pricing import price_for

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicLLM:
    """The SDK handles retries and timeouts (LLM_MAX_RETRIES, LLM_TIMEOUT_S)."""

    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self.name = model or settings.llm_model
        self._settings = settings
        self._price = price_for(settings, self.name)
        self._client = client or anthropic.AsyncAnthropic(
            timeout=settings.llm_timeout_s, max_retries=settings.llm_max_retries
        )
        # Haiku has no server-side fallback model.
        self._fallbacks = settings.llm_fallbacks and "haiku" not in self.name

    async def complete(
        self,
        *,
        agent: str,
        system: str,
        messages: list[dict[str, Any]],
        schema: type[BaseModel],
        tools: list[dict[str, Any]] | None = None,
        allow_tools: bool = True,
    ) -> LLMReply:
        request: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self._settings.llm_max_output_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": self._settings.llm_effort},
            "output_format": schema,
        }
        if tools:
            request["tools"] = tools
            # Tool loops resend a growing conversation, so caching pays off there.
            request["cache_control"] = {"type": "ephemeral"}
            request["tool_choice"] = {"type": "auto" if allow_tools else "none"}
        if self._fallbacks:
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = "default"
        try:
            response = await self._client.beta.messages.parse(**request)
        except anthropic.APITimeoutError as exc:
            raise LLMError("the LLM request timed out after retries") from exc
        except anthropic.AuthenticationError as exc:
            raise LLMError("the LLM rejected the credentials") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("the LLM is still rate limited after retries") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"the LLM returned HTTP {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("the LLM could not be reached") from exc
        except anthropic.AnthropicError as exc:
            raise LLMError(f"the LLM client failed: {type(exc).__name__}") from exc
        except (ValidationError, ValueError) as exc:
            raise LLMError("the LLM returned output that does not match the schema") from exc
        return self._to_reply(response)

    def _to_reply(self, response: Any) -> LLMReply:
        raw = response.usage
        usage = Usage(
            input_tokens=raw.input_tokens,
            output_tokens=raw.output_tokens,
            cache_read_tokens=raw.cache_read_input_tokens or 0,
            cache_write_tokens=raw.cache_creation_input_tokens or 0,
        )
        cost = self._price.cost(usage)
        if response.stop_reason == "tool_use":
            calls = [
                ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
                for block in response.content
                if block.type == "tool_use"
            ]
            return LLMReply(content=response.content, tool_calls=calls, usage=usage, cost=cost)
        parsed = response.parsed_output if response.stop_reason == "end_turn" else None
        # An unusable answer still costs money, so return it and let the caller record the usage.
        return LLMReply(content=response.content, parsed=parsed, usage=usage, cost=cost)
