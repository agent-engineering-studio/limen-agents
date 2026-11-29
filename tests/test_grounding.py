"""KG grounding: the client, the cached service and the citation block, with no network."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx
import structlog
from pydantic import SecretStr

from limen_agents.grounding import (
    GroundingQuery,
    GroundingResult,
    GroundingService,
    KgClient,
    Passage,
    cache_key,
    format_citations,
    without_citations,
)


def _query(top_k: int = 3) -> GroundingQuery:
    return GroundingQuery(region="Puglia", mechanism="meteo_trigger", top_k=top_k)


def _passage(**kw: Any) -> Passage:
    base: dict[str, Any] = {
        "source": "doi://1",
        "title": "Caine 1980",
        "snippet": "...",
        "citation": "Caine 1980",
        "score": 0.9,
    }
    return Passage.model_validate(base | kw)


# ---------------------------------------------------------------------------
# KgClient
# ---------------------------------------------------------------------------
async def test_disabled_kg_returns_empty_without_calling_network() -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post("http://localhost:8000/query")
        result = await KgClient(enabled=False).query(_query())
    assert result.is_empty
    assert not route.called


@respx.mock
async def test_happy_path_returns_passages() -> None:
    body = {
        "passages": [
            {
                "source": "doi://1234",
                "title": "Caine thresholds for southern Italy",
                "snippet": "Empirical I-D thresholds calibrated for...",
                "citation": "Caine 1980; Brunetti et al. 2010",
                "score": 0.91,
            },
            {
                "source": "doi://5678",
                "title": "Post-fire destabilization in Mediterranean slopes",
                "snippet": "Burn severity correlates with ...",
                "citation": "Cannon & DeGraff 2009",
                "score": 0.74,
            },
            "not a passage",
            {"source": "doi://bad", "score": 7.5},
        ]
    }
    route = respx.post("https://kg.test/query").mock(return_value=httpx.Response(200, json=body))
    async with KgClient(base_url="https://kg.test/", timeout_seconds=2.0) as client:
        result = await client.query(_query())
    assert route.called
    assert len(result.passages) == 2
    assert result.passages[0].source == "doi://1234"
    assert result.passages[0].score == pytest.approx(0.91)


@respx.mock
async def test_query_payload_carries_thread_id_query_and_token() -> None:
    route = respx.post("https://kg.test/query").mock(
        return_value=httpx.Response(200, json={"passages": []})
    )
    async with httpx.AsyncClient() as shared:
        client = KgClient(base_url="https://kg.test", api_token="s3cret", http_client=shared)
        await client.query(_query())
        await client.aclose()  # a shared client is the caller's
        assert not shared.is_closed
    sent = route.calls[0].request
    body = json.loads(sent.content)
    assert body["thread_id"] == "landslide-kb"
    assert body["query"] == {"region": "Puglia", "mechanism": "meteo_trigger", "top_k": 3}
    assert sent.headers["authorization"] == "Bearer s3cret"


@respx.mock
async def test_without_a_token_no_authorization_header() -> None:
    route = respx.post("https://kg.test/query").mock(
        return_value=httpx.Response(200, json={"passages": []})
    )
    await KgClient(base_url="https://kg.test", api_token=SecretStr("")).query(_query())
    assert "authorization" not in route.calls[0].request.headers


def test_the_token_never_shows() -> None:
    client = KgClient(api_token="s3cret")
    assert "s3cret" not in repr(client)
    assert isinstance(client.api_token, SecretStr)
    assert client.api_token.get_secret_value() == "s3cret"


@pytest.mark.parametrize(
    ("response", "event"),
    [
        (httpx.Response(503), "kg.query.http_error"),
        (httpx.TimeoutException("slow"), "kg.query.timeout"),
        (RuntimeError("boom"), "kg.query.unexpected_error"),
        (httpx.Response(200, text="not-json"), "kg.query.decode_error"),
    ],
)
async def test_failures_return_empty_not_raise(response: Any, event: str) -> None:
    with respx.mock() as mock:
        route = mock.post("https://kg.test/query")
        if isinstance(response, httpx.Response):
            route.mock(return_value=response)
        else:
            route.mock(side_effect=response)
        with structlog.testing.capture_logs() as logs:
            result = await KgClient(base_url="https://kg.test", timeout_seconds=0.05).query(
                _query()
            )
    assert result.is_empty
    assert [e["event"] for e in logs] == [event]


@pytest.mark.parametrize("body", [[1, 2], {"passages": {"a": 1}}])
async def test_an_unexpected_body_is_empty(body: Any) -> None:
    with respx.mock() as mock:
        mock.post("https://kg.test/query").mock(return_value=httpx.Response(200, json=body))
        assert (await KgClient(base_url="https://kg.test").query(_query())).is_empty


@respx.mock
async def test_top_k_is_capped_client_side() -> None:
    """Sidecar returned 10 — we asked for 3 — only 3 surfaced."""
    body = {
        "passages": [
            {
                "source": f"doi://{i}",
                "title": f"Paper {i}",
                "snippet": "...",
                "citation": f"Ref {i}",
                "score": 0.9 - 0.05 * i,
            }
            for i in range(10)
        ]
    }
    respx.post("https://kg.test/query").mock(return_value=httpx.Response(200, json=body))
    result = await KgClient(base_url="https://kg.test").query(_query())
    assert len(result.passages) == 3


# ---------------------------------------------------------------------------
# GroundingService
# ---------------------------------------------------------------------------
class _StubCache:
    """In-memory stand-in for the application's cache."""

    def __init__(self, *, fail: bool = False) -> None:
        self.store: dict[str, Any] = {}
        self.ttls: list[int] = []
        self.fail = fail

    async def get_json(self, key: str) -> Any | None:
        if self.fail:
            raise RuntimeError("db down")
        return self.store.get(key)

    async def set_json(self, key: str, value: Any, *, ttl_seconds: int) -> None:
        if self.fail:
            raise RuntimeError("db down")
        self.ttls.append(ttl_seconds)
        self.store[key] = value


class _StubClient:
    """Records query calls + returns canned results."""

    def __init__(self, response: GroundingResult) -> None:
        self.response = response
        self.calls = 0

    async def query(self, query: GroundingQuery) -> GroundingResult:
        self.calls += 1
        return self.response


def test_cache_key_is_stable_across_top_k_changes() -> None:
    """Same (region, mechanism) ⇒ same cache key, regardless of top_k."""
    a = cache_key(GroundingQuery(region="Puglia", mechanism="meteo_trigger", top_k=3))
    b = cache_key(GroundingQuery(region="Puglia", mechanism="meteo_trigger", top_k=10))
    assert a == b == "kg.grounding.v1|puglia|meteo_trigger"


def test_cache_key_is_region_case_insensitive() -> None:
    a = cache_key(GroundingQuery(region="puglia", mechanism="meteo_trigger"))
    b = cache_key(GroundingQuery(region=" PUGLIA ", mechanism="meteo_trigger"))
    assert a == b
    assert "emilia-romagna" in cache_key(
        GroundingQuery(region="Emilia Romagna", mechanism="meteo_trigger")
    )


def test_cache_key_distinguishes_mechanism() -> None:
    a = cache_key(GroundingQuery(region="Puglia", mechanism="meteo_trigger"))
    b = cache_key(GroundingQuery(region="Puglia", mechanism="seismic_event"))
    assert a != b


async def test_service_returns_empty_when_kg_disabled() -> None:
    cache = _StubCache()
    stub = _StubClient(GroundingResult(query=_query(), passages=(_passage(),)))
    service = GroundingService(client=stub, cache=cache, enabled=False)
    assert (await service.ground(_query())).is_empty
    assert stub.calls == 0 and cache.store == {}


async def test_first_call_hits_client_second_call_hits_cache() -> None:
    cache = _StubCache()
    stub = _StubClient(GroundingResult(query=_query(), passages=(_passage(),)))
    service = GroundingService(client=stub, cache=cache, cache_ttl_seconds=600)

    a = await service.ground(_query())
    b = await service.ground(_query())

    assert stub.calls == 1, "second identical query MUST hit the cache"
    assert len(a.passages) == len(b.passages) == 1
    assert a.passages[0] == b.passages[0]
    assert cache.ttls == [600]


async def test_the_cached_set_is_sliced_to_top_k() -> None:
    cache = _StubCache()
    passages = tuple(_passage(source=f"doi://{i}") for i in range(4))
    service = GroundingService(
        client=_StubClient(GroundingResult(query=_query(4), passages=passages)), cache=cache
    )
    await service.ground(_query(4))
    assert len((await service.ground(_query(2))).passages) == 2


async def test_empty_result_is_also_cached() -> None:
    """A null result is cached so we don't repeatedly query a sidecar
    whose corpus hasn't been ingested yet."""
    stub = _StubClient(GroundingResult(query=_query(), passages=()))
    service = GroundingService(client=stub, cache=_StubCache())
    await service.ground(_query())
    await service.ground(_query())
    assert stub.calls == 1


async def test_different_mechanism_misses_cache_separately() -> None:
    stub = _StubClient(GroundingResult(query=_query(), passages=(_passage(),)))
    service = GroundingService(client=stub, cache=_StubCache())
    await service.ground(GroundingQuery(region="Puglia", mechanism="meteo_trigger"))
    await service.ground(GroundingQuery(region="Puglia", mechanism="seismic_event"))
    assert stub.calls == 2


async def test_a_broken_cache_does_not_stop_grounding() -> None:
    stub = _StubClient(GroundingResult(query=_query(), passages=(_passage(),)))
    service = GroundingService(client=stub, cache=_StubCache(fail=True))
    with structlog.testing.capture_logs() as logs:
        result = await service.ground(_query())
    assert len(result.passages) == 1
    assert [e["event"] for e in logs] == ["kg.ground.cache_get_error", "kg.ground.cache_set_error"]


@pytest.mark.parametrize(
    "raw",
    [
        "not a dict",
        {"passages": "nope"},
        {"passages": [{"source": "x"}, "y"]},
    ],
)
async def test_a_garbled_cache_entry_is_empty(raw: Any) -> None:
    cache = _StubCache()
    cache.store[cache_key(_query())] = raw
    stub = _StubClient(GroundingResult(query=_query(), passages=(_passage(),)))
    result = await GroundingService(client=stub, cache=cache).ground(_query())
    assert result.is_empty and stub.calls == 0


async def test_a_slow_client_hits_the_outer_timeout() -> None:
    import asyncio

    class _Slow:
        async def query(self, query: GroundingQuery) -> GroundingResult:
            await asyncio.sleep(5)
            raise AssertionError("unreachable")

    service = GroundingService(client=_Slow(), cache=_StubCache(), timeout_seconds=0.01)
    with structlog.testing.capture_logs() as logs:
        assert (await service.ground(_query())).is_empty
    assert logs[0]["event"] == "kg.ground.timeout_outer"


# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------
def test_citations_block() -> None:
    result = GroundingResult(
        query=_query(),
        passages=(
            _passage(title="Paper A", citation="Ref A"),
            _passage(title="Same", citation="Same"),
            _passage(title="", citation="", source="doi://only"),
            _passage(title="Fourth", citation="Ref 4"),
        ),
    )
    block = format_citations(result)
    assert block == "**Fonti**\n- Paper A — Ref A\n- Same\n- doi://only"
    assert format_citations(GroundingResult(query=_query(), passages=())) == ""
    story = "Un racconto con 3 numeri."
    assert without_citations(f"{story}\n\n{block}") == story
    assert without_citations(story) == story
