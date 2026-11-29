"""The MCP server and the A2A agent, in process, with the libraries faked at the edge."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from limen_core.evidence import Clients
from mcp.client import Client

from limen_agents import __version__
from limen_agents.a2a import USAGE, agent_card, create_app, evidence_answer
from limen_agents.checks import evaluate_briefing, unknown_numbers
from limen_agents.mcp_server import create_server, instructions


class _Fake:
    async def __aenter__(self) -> _Fake:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


def _clients() -> Clients:
    return Clients(
        radar=_Fake, idrogeo=_Fake, ingv=_Fake, http=_Fake, ems=_Fake, egms=_Fake, glofas=_Glofas
    )


class _Store:
    folder = "store"

    def __init__(self, places: int = 1) -> None:
        self.count = places

    def nearest(self, lon: float, lat: float) -> Any:
        return None if self.count == 0 else (type("P", (), {"id": "faenza"})(), 2.0)


class _Glofas:
    """A GloFAS store with one place, Faenza, 2 km from every point."""

    async def __aenter__(self) -> _Store:
        return _Store()

    async def __aexit__(self, *_: object) -> None:
        return None


@pytest.fixture
def libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    import copernicus_ems.facts as ems
    import dpc_radar.facts as dpc
    import effis_client.facts as effis
    import egms_client.answers as egms
    import firms_client.answers as firms
    import glofas_ewds.facts as glofas
    import ingv_shakemap.facts as shake
    import ispra_idrogeo.facts as ispra
    from copernicus_ems import EmsError
    from dpc_radar import DpcRadarError
    from egms_client import EgmsError

    async def rain_at(self: Any, lon: float, lat: float, hours: int = 1) -> dict[str, Any]:
        if hours == 2:
            raise DpcRadarError("the DPC publishes the rain of [1, 3, 6, 12, 24] hours, not of 2")
        return {"mm": 12.5, "hours": hours}

    async def storm_now(self: Any, *box: float) -> dict[str, Any]:
        return {"count": 1, "box": list(box)}

    async def near(idrogeo: Any, lat: float, lon: float, radius_m: float, limit: int) -> Any:
        return {"count": 3, "radius_m": radius_m}

    async def history(self: Any, lon: float, lat: float, **kw: Any) -> Any:
        return {"events": [], "within_km": kw["within_km"]}

    async def danger(self: Any, lon: float, lat: float, *, day: str | None = None) -> Any:
        return {"day": day}

    async def fires(client: Any, country: str, year: int, bbox: list[float], **kw: Any) -> Any:
        return {"country": country, "year": year}

    monkeypatch.setattr(dpc.Facts, "rain_at", rain_at)
    monkeypatch.setattr(dpc.Facts, "storm_now", storm_now)
    monkeypatch.setattr(ispra, "landslides_near", near)
    monkeypatch.setattr(shake.Facts, "history", history)
    monkeypatch.setattr(effis.Facts, "danger", danger)
    monkeypatch.setattr(firms, "fires_in_area", fires)

    def summary(self: Any, place_id: str) -> dict[str, Any]:
        return {"river": {"place": place_id}, "discharge": {"m3s": 58.0}, "forecast": {"days": []}}

    async def activations(client: Any, **kw: Any) -> Any:
        if kw["since"] == "bad":
            raise EmsError("not reachable")
        return {"total": 1, "returned": 1, "activations": [{"code": "EMSR800"}], "asked": kw}

    async def velocity_at(archive: Any, lon: float, lat: float, **kw: Any) -> Any:
        if kw["release"] == "2015_2019":
            raise EgmsError("no such release")
        return {"velocity_mm_per_year": -3.2, "component": kw["component"]}

    monkeypatch.setattr(glofas.Facts, "summary", summary)
    monkeypatch.setattr(ems, "list_activations", activations)
    monkeypatch.setattr(egms, "velocity_at", velocity_at)


def _data(result: Any) -> Any:
    assert not result.is_error, result.content
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


def test_instructions_join_every_library_rule() -> None:
    text = instructions()
    for source in ("Protezione Civile", "ISPRA", "INGV", "EFFIS", "FIRMS"):
        assert source in text
    for source in ("GloFAS 4", "Rapid Mapping", "European Ground Motion Service"):
        assert source in text


@pytest.mark.usefixtures("libraries")
async def test_the_mcp_tools_read_the_libraries() -> None:
    async def assessments(aoi: str) -> dict[str, Any]:
        """An application tool: Limen's own data."""
        return {"aoi": aoi, "cells": 3}

    server = create_server(clients=_clients, extra_tools=[assessments])
    async with Client(server) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        assert {
            "rain_at",
            "storms_now",
            "landslides_near",
            "earthquakes_near",
            "fire_danger",
            "fires_in_area",
            "river_discharge",
            "flood_activations",
            "ground_motion",
            "evidence",
            "check_numbers",
            "assessments",
        } <= names
        assert _data(await client.call_tool("rain_at", {"lon": 15.5, "lat": 38.2}))["mm"] == 12.5
        assert _data(
            await client.call_tool("storms_now", {"west": 1, "south": 2, "east": 3, "north": 4})
        )["box"] == [1, 2, 3, 4]
        assert (
            _data(await client.call_tool("landslides_near", {"lat": 38, "lon": 15}))["count"] == 3
        )
        assert (
            _data(await client.call_tool("earthquakes_near", {"longitude": 15, "latitude": 38}))[
                "within_km"
            ]
            == 50
        )
        assert (
            _data(
                await client.call_tool("fire_danger", {"lon": 15, "lat": 38, "day": "2026-08-01"})
            )["day"]
            == "2026-08-01"
        )
        assert (
            _data(
                await client.call_tool(
                    "fires_in_area", {"west": 1, "south": 2, "east": 3, "north": 4, "year": 2024}
                )
            )["year"]
            == 2024
        )
        assert _data(await client.call_tool("assessments", {"aoi": "x"}))["cells"] == 3
        got = _data(
            await client.call_tool(
                "evidence",
                {
                    "hazard": "flood",
                    "cells": [{"id": "a", "lon": 15, "lat": 38}],
                    "bbox": [1, 2, 3, 4],
                },
            )
        )
        assert [e["reading"] for e in got["evidence"]] == [
            "radar_rain",
            "radar_storms",
            "river_discharge",
            "flood_activations",
        ]
        assert "<evidence>" in got["text"]
        checked = _data(
            await client.call_tool(
                "check_numbers", {"text": "12.5 mm, 99 frane", "source": "mm 12.5"}
            )
        )
        assert checked == {"not_in_the_source": ["99"], "faithful": False}

        refused = await client.call_tool("rain_at", {"lon": 15, "lat": 38, "hours": 2})
        assert refused.is_error and "not of 2" in refused.content[0].text
        bad_day = await client.call_tool("fire_danger", {"lon": 15, "lat": 38, "day": "ieri"})
        assert bad_day.is_error and "YYYY-MM-DD" in bad_day.content[0].text
        bad_cells = await client.call_tool("evidence", {"hazard": "flood", "cells": [{"id": "a"}]})
        assert bad_cells.is_error


@pytest.mark.usefixtures("libraries")
async def test_the_copernicus_tools() -> None:
    server = create_server(clients=_clients)
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        for name in ("river_discharge", "flood_activations", "ground_motion"):
            annotations = tools[name].annotations
            assert annotations is not None and annotations.read_only_hint is True

        river = _data(await client.call_tool("river_discharge", {"lon": 11.9, "lat": 44.3}))
        assert river["place_id"] == "faenza" and river["distance_km"] == 2.0
        assert river["discharge"]["m3s"] == 58.0 and "days" not in river["forecast"]
        far = await client.call_tool("river_discharge", {"lon": 11.9, "lat": 44.3, "within_km": 1})
        assert far.is_error and "within 1 km" in far.content[0].text

        got = _data(
            await client.call_tool(
                "flood_activations", {"until": "2026-11-20", "days": 10, "categories": ["Flood"]}
            )
        )
        assert got["asked"] == {
            "country": "Italy",
            "categories": ["Flood"],
            "since": "2026-11-10",
            "until": "2026-11-20",
            "limit": 5,
        }
        bad_day = await client.call_tool("flood_activations", {"until": "ieri"})
        assert bad_day.is_error and "YYYY-MM-DD" in bad_day.content[0].text

        motion = _data(await client.call_tool("ground_motion", {"lon": 15, "lat": 38}))
        assert motion == {"velocity_mm_per_year": -3.2, "component": "U"}
        refused = await client.call_tool(
            "ground_motion", {"lon": 15, "lat": 38, "release": "2015_2019"}
        )
        assert refused.is_error and "egms_client: no such release" in refused.content[0].text
        bad = await client.call_tool("ground_motion", {"lon": 15, "lat": 38, "component": "N"})
        assert bad.is_error and "component" in bad.content[0].text


async def test_ground_motion_without_a_key_is_an_error_not_a_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EGMS_SERVICE_KEY", raising=False)
    monkeypatch.delenv("EGMS_SERVICE_KEY_FILE", raising=False)
    server = create_server(clients=Clients)
    async with Client(server) as client:
        result = await client.call_tool("ground_motion", {"lon": 15, "lat": 38})
    assert result.is_error and "EGMS_SERVICE_KEY" in result.content[0].text


async def test_an_empty_glofas_store_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class Empty(_Glofas):
        async def __aenter__(self) -> _Store:
            return _Store(places=0)

    server = create_server(clients=lambda: Clients(glofas=Empty))
    async with Client(server) as client:
        result = await client.call_tool("river_discharge", {"lon": 15, "lat": 38})
    assert result.is_error and "no places" in result.content[0].text


def test_the_agent_card() -> None:
    card = agent_card("http://127.0.0.1:8791/a2a")
    assert card.name == "Limen" and card.version == __version__
    assert card.supported_interfaces[0].url.endswith("/a2a")
    assert [s.id for s in card.skills] == ["evidence"]


def _send(text: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "SendMessage",
        "params": {"message": {"messageId": "m1", "role": "ROLE_USER", "parts": [{"text": text}]}},
    }


async def _ask(app: Any, text: str) -> str:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        card = await c.get("/.well-known/agent-card.json")
        assert card.status_code == 200 and card.json()["name"] == "Limen"
        reply = await c.post("/a2a", json=_send(text), headers={"A2A-Version": "1.0"})
    parts = reply.json()["result"]["message"]["parts"]
    return str(parts[0]["text"])


async def test_the_a2a_agent_answers_with_any_function() -> None:
    async def echo(text: str) -> str:
        return f"heard: {text}"

    assert await _ask(create_app(echo), "ciao") == "heard: ciao"


@pytest.mark.usefixtures("libraries")
async def test_the_default_answer_is_the_evidence() -> None:
    answer = evidence_answer(_clients)
    assert await answer("not json") == USAGE
    request = json.dumps({"hazard": "landslide", "cells": [{"id": "a", "lon": 15, "lat": 38}]})
    text = await _ask(create_app(answer), request)
    assert "<evidence>" in text and "radar_rain" in text
    nothing = json.dumps({"hazard": "volcano", "cells": []})
    assert "No source answered" in await answer(nothing)


def test_checks() -> None:
    assert unknown_numbers("caddero 48,6 mm e 3 frane", "rain 48.6 count 3") == []
    assert unknown_numbers("caddero 50 mm", "rain 48.6") == ["50"]
    short = evaluate_briefing("- emergenza", allowed_numbers=set())
    assert not short.passed and any("emergenza" in v for v in short.violations)


async def test_an_application_server_has_only_its_tools() -> None:
    from mcp.server.extension import Extension, MethodBinding
    from mcp_types import RequestParams

    from limen_agents.mcp_server import WRITES, Tool

    async def summary(aoi: str) -> dict[str, Any]:
        """Read the latest assessment."""
        return {"aoi": aoi}

    async def run_job(aoi: str) -> dict[str, Any]:
        """Run a job: it writes."""
        return {"ran": aoi}

    async def listing(_ctx: Any, _params: RequestParams) -> dict[str, Any]:
        return {"events": []}

    class Events(Extension):
        identifier = "it.example/events"

        def methods(self) -> list[MethodBinding]:
            return [MethodBinding("events/list", RequestParams, listing)]

    def no_clients() -> Clients:
        raise AssertionError("an application server opens no library client")

    server = create_server(
        clients=no_clients,
        evidence_tools=False,
        instructions="Only the app.",
        name="app-ops",
        extra_tools=[summary, Tool(run_job, name="tool_run_job", annotations=WRITES)],
        extensions=[Events()],
    )
    async with Client(server) as client:
        assert client.instructions == "Only the app."
        assert client.server_info is not None and client.server_info.name == "app-ops"
        assert "it.example/events" in (client.server_capabilities.extensions or {})
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {"summary", "tool_run_job"}
        assert tools["summary"].annotations is not None
        assert tools["summary"].annotations.read_only_hint is True
        written = tools["tool_run_job"].annotations
        assert written is not None and written.read_only_hint is False
        assert _data(await client.call_tool("tool_run_job", {"aoi": "x"})) == {"ran": "x"}
