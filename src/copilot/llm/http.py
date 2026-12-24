"""One HTTP request with retries, shared by the clients that have no SDK."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from copilot.llm.base import LLMError

MAX_WAIT_S = 30.0


async def post(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str],
    timeout_s: float,
    retries: int,
    backoff_s: float,
    transport: httpx.AsyncBaseTransport | None = None,
    not_found: str = "",
) -> dict[str, Any]:
    """Timeouts, rate limits and server errors are retried. Raises `LLMError` when all fail."""
    problem = ""
    timeout = httpx.Timeout(timeout_s, connect=10)
    async with httpx.AsyncClient(transport=transport, timeout=timeout, headers=headers) as client:
        for attempt in range(retries + 1):
            wait = backoff_s * 2**attempt
            try:
                response = await client.post(url, json=body)
            except httpx.ConnectError:
                problem = "the LLM could not be reached"
            except httpx.TimeoutException:
                problem = "the LLM request timed out after retries"
            except httpx.TransportError:
                problem = "the connection to the LLM was lost"
            else:
                if response.is_success:
                    return _json(response)
                problem = _explain(response, not_found)
                if not can_retry(response):
                    break
                wait = max(wait, retry_after(response))
            if attempt < retries:
                await asyncio.sleep(min(wait, MAX_WAIT_S))
    raise LLMError(problem)


def can_retry(response: httpx.Response) -> bool:
    if response.status_code == 429:
        return "insufficient_quota" not in response.text
    return response.status_code >= 500


def retry_after(response: httpx.Response) -> float:
    try:
        return float(response.headers.get("retry-after", 0))
    except ValueError:
        return 0.0


def _explain(response: httpx.Response, not_found: str) -> str:
    code = response.status_code
    if code in (401, 403):
        return "the LLM rejected the credentials"
    if "insufficient_quota" in response.text:
        return "the LLM account has no credit left, check its billing page"
    if code == 429:
        return "the LLM is still rate limited after retries"
    if code == 404 and not_found:
        return not_found
    return f"the LLM returned HTTP {code}: {response.text[:300]}"


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise LLMError("the LLM sent a reply that could not be read")
    return body
