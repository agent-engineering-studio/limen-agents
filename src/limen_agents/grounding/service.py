"""Grounding service — a KG client plus a cache by (region, mechanism).

The cache key is intentionally narrow:

* ``region`` — the AOI's administrative region;
* ``mechanism`` — the RiskAnalyst's driver enum.

Same (region, mechanism) → same citations within the TTL. Different
top-K requests reuse the cached set; we slice client-side so the cache
hit stays warm regardless of the requested page size.

A cache MISS that yields an empty result is also persisted so we don't
hammer the sidecar with the same null query within the window — a
common "the KG isn't ingested yet" pattern.

The cache is the application's: anything with ``get_json`` and
``set_json`` (:class:`Cache`). Limen passes its Postgres ``app_cache``.
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

import structlog

from limen_agents.grounding.kg_client import DEFAULT_TIMEOUT_SECONDS
from limen_agents.grounding.schema import GroundingQuery, GroundingResult, Passage

_log = structlog.get_logger(__name__)

# Cache key prefix — keep stable so a refactor doesn't accidentally
# invalidate a live deployment's cache.
_CACHE_PREFIX = "kg.grounding.v1"

DEFAULT_CACHE_TTL_SECONDS = 3600
DEFAULT_TOP_K = 4


class Cache(Protocol):
    """The two methods of a JSON cache that :class:`GroundingService` calls."""

    async def get_json(self, key: str) -> Any | None:
        """The value stored under ``key``, or ``None`` when absent or expired."""
        ...

    async def set_json(self, key: str, value: Any, *, ttl_seconds: int) -> None:
        """Store a JSON-serialisable ``value`` under ``key`` for ``ttl_seconds``."""
        ...


class GroundingClient(Protocol):
    """What the service asks of a KG client: :class:`KgClient` is one."""

    async def query(self, query: GroundingQuery) -> GroundingResult:
        """The passages for ``query``; an empty result on any failure."""
        ...


def _normalise_region(region: str) -> str:
    return region.strip().lower().replace(" ", "-")


def cache_key(query: GroundingQuery) -> str:
    return f"{_CACHE_PREFIX}|{_normalise_region(query.region)}|{query.mechanism.lower()}"


class GroundingService:
    """Cached KG client with a hard timeout ceiling.

    The advisory contract: ``ground(query)`` always returns a typed
    :class:`GroundingResult`. Empty passages = "no citations" — the
    BriefingAgent's job is to render only what's present.

    Args:
        client: the KG client (a :class:`KgClient`, or anything with ``query``).
        cache: the application's JSON cache.
        enabled: ``False`` answers with an empty result, touching neither
            cache nor client.
        timeout_seconds: the outer ceiling on one client query.
        cache_ttl_seconds: how long a (region, mechanism) result stays cached.
        top_k: how many passages the BriefingAgent asks for.
    """

    def __init__(
        self,
        *,
        client: GroundingClient,
        cache: Cache,
        enabled: bool = True,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        cache_ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._client = client
        self._cache = cache
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self.top_k = top_k

    async def ground(self, query: GroundingQuery) -> GroundingResult:
        if not self.enabled:
            return GroundingResult(query=query, passages=())

        key = cache_key(query)
        cached = await self._safe_cache_get(key)
        if cached is not None:
            return _materialise_from_cache(query, cached)

        try:
            result = await asyncio.wait_for(
                self._client.query(query),
                timeout=self.timeout_seconds,
            )
        except TimeoutError:
            _log.warning(
                "kg.ground.timeout_outer",
                timeout_s=self.timeout_seconds,
            )
            result = GroundingResult(query=query, passages=())

        await self._safe_cache_set(key, _to_cacheable(result))
        return result

    async def _safe_cache_get(self, key: str) -> Any | None:
        try:
            return await self._cache.get_json(key)
        except Exception as exc:
            _log.warning("kg.ground.cache_get_error", error=str(exc), key=key)
            return None

    async def _safe_cache_set(self, key: str, value: Any) -> None:
        try:
            await self._cache.set_json(key, value, ttl_seconds=self.cache_ttl_seconds)
        except Exception as exc:
            _log.warning("kg.ground.cache_set_error", error=str(exc), key=key)


def _to_cacheable(result: GroundingResult) -> dict[str, Any]:
    return {
        "passages": [p.model_dump(mode="json") for p in result.passages],
    }


def _materialise_from_cache(query: GroundingQuery, raw: Any) -> GroundingResult:
    if not isinstance(raw, dict):
        return GroundingResult(query=query, passages=())
    items = raw.get("passages") or []
    out: list[Passage] = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                try:
                    out.append(Passage.model_validate(item))
                except Exception:
                    continue
    return GroundingResult(query=query, passages=tuple(out[: query.top_k]))


__all__ = [
    "DEFAULT_CACHE_TTL_SECONDS",
    "DEFAULT_TOP_K",
    "Cache",
    "GroundingClient",
    "GroundingService",
    "cache_key",
]
