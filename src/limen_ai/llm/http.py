"""The POST the self-hosted providers use: a few retries on what means "try again"."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import httpx

RETRY_STATUS = frozenset({429, 502, 503, 504})

#: ``(url, json, headers, timeout_s) -> response``; a caller can bring its own.
Post = Callable[
    [str, Mapping[str, Any], Mapping[str, str] | None, float], Awaitable[httpx.Response]
]


async def post_with_retry(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str] | None,
    timeout_s: float,
    *,
    attempts: int = 3,
    backoff_s: float = 1.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.Response:
    """The response, retried on timeouts, connection errors, 429 and 502-504.

    A 4xx that is not 429 is returned as it is: the caller says what it means.
    """
    async with httpx.AsyncClient(timeout=timeout_s, transport=transport) as client:
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = await client.post(url, json=dict(payload), headers=dict(headers or {}))
            except (httpx.TimeoutException, httpx.TransportError):
                if last:
                    raise
            else:
                if response.status_code not in RETRY_STATUS or last:
                    return response
            await asyncio.sleep(backoff_s * 2**attempt)
    raise AssertionError("unreachable")  # pragma: no cover


__all__ = ["RETRY_STATUS", "Post", "post_with_retry"]
