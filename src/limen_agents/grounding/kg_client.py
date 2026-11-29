"""Thin async client over the KG sidecar's ``POST /query`` endpoint.

The sidecar exposes both REST and MCP — this client speaks REST for
simplicity (one less moving piece). Every error path returns an
**empty** :class:`GroundingResult` rather than raising — the
BriefingAgent treats empty as "no citations".

The settings are constructor parameters: an application reads them from
its own configuration and passes them in. Pass ``http_client`` to share
an application-wide :class:`httpx.AsyncClient` (connection pooling,
User-Agent); without one the client opens its own on first use, and
:meth:`KgClient.aclose` closes it.
"""

from __future__ import annotations

from types import TracebackType
from typing import Any

import httpx
import structlog
from pydantic import SecretStr, ValidationError

from limen_agents.grounding.schema import GroundingQuery, GroundingResult, Passage

_log = structlog.get_logger(__name__)

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_THREAD_ID = "landslide-kb"
DEFAULT_TIMEOUT_SECONDS = 3.0


def _empty_result(query: GroundingQuery) -> GroundingResult:
    return GroundingResult(query=query, passages=())


class KgClient:
    """Async REST client for the KG sidecar's ``POST /query`` endpoint.

    Args:
        base_url: the sidecar's REST root; ``/query`` is appended.
        thread_id: the stable thread under which the corpus is ingested.
        timeout_seconds: the per-call budget. The briefing must never stall
            waiting for the KG, so keep it short.
        api_token: optional bearer token; ``None`` (or empty) means
            unauthenticated. Kept as :class:`~pydantic.SecretStr`, so it
            never shows in a ``repr`` or a log.
        enabled: ``False`` answers every query with an empty result and
            no network call.
        http_client: an :class:`httpx.AsyncClient` to share; the caller
            owns it and closes it.
    """

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        thread_id: str = DEFAULT_THREAD_ID,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        api_token: SecretStr | str | None = None,
        enabled: bool = True,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url
        self.thread_id = thread_id
        self.timeout_seconds = timeout_seconds
        self.api_token: SecretStr | None = (
            SecretStr(api_token) if isinstance(api_token, str) else api_token
        )
        self.enabled = enabled
        self._http = http_client
        self._owns_http = http_client is None

    def __repr__(self) -> str:
        return (
            f"KgClient(base_url={self.base_url!r}, thread_id={self.thread_id!r}, "
            f"timeout_seconds={self.timeout_seconds!r}, api_token={self.api_token!r}, "
            f"enabled={self.enabled!r})"
        )

    async def __aenter__(self) -> KgClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP client this instance opened; a shared one is left alone."""
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(follow_redirects=True)
        return self._http

    async def query(self, query: GroundingQuery) -> GroundingResult:
        """Ask the sidecar; return an empty result on any failure.

        The timeout is the per-call budget — the briefing must NEVER
        stall waiting for the KG, so this short ceiling is non-negotiable.
        """
        if not self.enabled:
            return _empty_result(query)

        url = f"{self.base_url.rstrip('/')}/query"
        api_token = self.api_token.get_secret_value() if self.api_token is not None else None
        headers: dict[str, str] = {"content-type": "application/json"}
        if api_token:
            headers["authorization"] = f"Bearer {api_token}"

        payload: dict[str, Any] = {
            "thread_id": self.thread_id,
            "query": query.model_dump(mode="json"),
        }

        client = self._client()
        try:
            response = await client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            _log.warning(
                "kg.query.timeout",
                error=str(exc),
                timeout_s=self.timeout_seconds,
            )
            return _empty_result(query)
        except httpx.HTTPError as exc:
            _log.warning(
                "kg.query.http_error",
                error=str(exc),
                error_type=type(exc).__name__,
            )
            return _empty_result(query)
        except Exception as exc:
            _log.warning(
                "kg.query.unexpected_error",
                error=str(exc),
                error_type=type(exc).__name__,
            )
            return _empty_result(query)

        try:
            body = response.json()
        except (ValueError, httpx.DecodingError) as exc:
            _log.warning("kg.query.decode_error", error=str(exc))
            return _empty_result(query)

        return _coerce_passages(query, body)


def _coerce_passages(query: GroundingQuery, body: Any) -> GroundingResult:
    """Map the sidecar response into a typed :class:`GroundingResult`.

    The sidecar may evolve; we narrowly read the ``passages`` list +
    accept any item shape Pydantic can validate. Extra fields are
    discarded by the schema's ``extra=forbid`` per-item validator,
    so we filter known fields before constructing.
    """
    if not isinstance(body, dict):
        return _empty_result(query)
    items = body.get("passages") or []
    if not isinstance(items, list):
        return _empty_result(query)
    out: list[Passage] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        candidate = {
            "source": str(item.get("source", "")),
            "title": str(item.get("title", "")),
            "snippet": str(item.get("snippet", "")),
            "citation": str(item.get("citation", "")),
            "score": float(item.get("score", 0.0)),
        }
        try:
            out.append(Passage.model_validate(candidate))
        except ValidationError as exc:
            _log.debug("kg.query.passage_validation_error", error=str(exc))
            continue
    return GroundingResult(query=query, passages=tuple(out[: query.top_k]))


__all__ = ["DEFAULT_BASE_URL", "DEFAULT_THREAD_ID", "DEFAULT_TIMEOUT_SECONDS", "KgClient"]
