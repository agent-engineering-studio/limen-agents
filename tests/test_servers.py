"""The MCP server and the A2A agent, in process, with the libraries faked at the edge."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from limen_core.evidence import Clients
from mcp.client import Client

from limen_agents import __version__
from limen_agents.a2a import USAGE, agent_card, create_app, evidence_answer
from limen_agents.checks import evaluate_briefing, unknown_numbers
from limen_agents.mcp_server import READING_RULES, create_server, instructions


class _Fake:
    async def __aenter__(self) -> _Fake:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


class _Icon2i:
    """An ICON-2I run that forecasts 1.5 mm in its first hour, nothing after."""

    start = datetime(2026, 12, 3, tzinfo=UTC)

    async def __aenter__(self) -> _Icon2i:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def hourly(
        self, points: list[tuple[float, float]], start: datetime, end: datetime
    ) -> dict[datetime, list[float | None]]:
        return {start: [1.5 for _ in points], start + timedelta(hours=1): [0.0 for _ in points]}


def _clients() -> Clients:
    # Every library faked: icon2i and imageserver would download for real.
    return Clients(
        radar=_Fake,
        idrogeo=_Fake,
        ingv=_Fake,
        http=_Fake,
        ems=_Fake,
        egms=_Fake,
        glofas=_Glofas,
        icon2i=_Icon2i,
        imageserver=_Fake,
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
    assert text.endswith(READING_RULES)
    for rule in ("never an alert", "not measured", "OBSERVED part", "first-issue", "attribution"):
        assert rule in READING_RULES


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
            "flood_activation_summary",
            "flood_water",
            "ground_motion",
            "ground_motion_before",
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
            "model_rain",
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


# ------------------------------------------------- ground motion before a day

LON, LAT = 16.05, 38.91  # a point in Calabria


def _egms_table(folder: Path, points: int = 6) -> str:
    """A small L3 CSV with its series in the 1 km cell around (LON, LAT); its tile.

    Each point sinks 5 mm/year, then 20 mm/year from 2024-12-01.
    """
    from egms_client.archive import tile_for_point, tile_id
    from egms_client.mosaic import lonlat_to_xy

    x, y = lonlat_to_xy(LON, LAT)
    tile = str(tile_id(tile_for_point(x, y)))
    cx, cy = math.floor(x / 1000) * 1000, math.floor(y / 1000) * 1000
    days = [date(2020, 12, 9) + timedelta(days=6 * k) for k in range(302)]
    turn = date(2024, 12, 1)
    header = ["pid", "easting", "northing", *(d.strftime("%Y%m%d") for d in days)]
    rows = [header]
    for i in range(points):
        values = []
        for d in days:
            v = -5.0 * (d - days[0]).days / 365.25
            if d > turn:
                v -= 15.0 * (d - turn).days / 365.25
            values.append(f"{v + 0.1 * ((i * 7 + d.day) % 3):.3f}")
        rows.append([f"P{i}", f"{cx + 50 + 100 * i:.1f}", f"{cy + 450:.1f}", *values])
    path = folder / f"EGMS_L3_{tile}_100km_U_2020_2025_1.csv"
    path.write_text("\n".join(",".join(r) for r in rows) + "\n")
    return tile


async def test_ground_motion_before_reads_the_table_on_disk(tmp_path: Path) -> None:
    tile = _egms_table(tmp_path)
    server = create_server(clients=lambda: Clients(egms_tables=lambda: nullcontext(tmp_path)))
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        annotations = tools["ground_motion_before"].annotations
        assert annotations is not None and annotations.read_only_hint is True

        a = _data(
            await client.call_tool(
                "ground_motion_before", {"lon": LON, "lat": LAT, "day": "2025-06-01"}
            )
        )
        assert a["tile"] == tile and a["as_of"] == "2025-06-01"
        assert a["points_used"] == 6 and a["reasons"] == []
        assert a["velocity_before"] == pytest.approx(-20.0, abs=2.0)
        assert a["velocity_long"] == pytest.approx(-5.0, abs=1.5)
        assert a["window_last"] < "2025-06-01"
        assert "not an alert" in a["note"] and a["attribution"].startswith("EGMS")

        few = _data(
            await client.call_tool(
                "ground_motion_before", {"lon": LON, "lat": LAT, "day": "2021-06-01"}
            )
        )
        assert few["velocity_before"] is None and few["reasons"]

        for args, words in (
            ({"day": "ieri"}, "YYYY-MM-DD"),
            ({"day": "2025-06-01", "window_days": 10}, "between 60 and 730"),
            ({"day": "2025-06-01", "component": "N"}, "component"),
        ):
            bad = await client.call_tool("ground_motion_before", {"lon": LON, "lat": LAT, **args})
            assert bad.is_error and words in bad.content[0].text


async def test_ground_motion_before_without_the_table_says_how_to_fetch_it(
    tmp_path: Path,
) -> None:
    server = create_server(clients=lambda: Clients(egms_tables=lambda: nullcontext(tmp_path)))
    async with Client(server) as client:
        result = await client.call_tool(
            "ground_motion_before", {"lon": LON, "lat": LAT, "day": "2025-06-01"}
        )
    text = result.content[0].text
    assert result.is_error and "egms_client:" in text and "egms init --tile" in text
    assert "--keep csv" in text


# ------------------------------------------------- one Copernicus EMS activation


@pytest.fixture
def activation(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """copernicus-ems faked: one activation, EMSR871; the places it was asked about."""
    import copernicus_ems.facts as ems

    asked: list[Any] = []

    async def summary(client: Any, code: str, *, hazard: str = "flood") -> dict[str, Any]:
        code = ems.activation_code(code)
        return {"code": code, "hazard": hazard, "products": [], "attribution": ems.ATTRIBUTION}

    async def water(client: Any, code: str, place: Any) -> dict[str, Any]:
        asked.append(place)
        return {
            "activation_code": ems.activation_code(code),
            "covered": True,
            "place_km2": 28.2,
            "observed_km2": 14.1,
            "water_km2": 1.4,
            "water_share_of_observed": 0.1,
            "attribution": ems.ATTRIBUTION,
        }

    monkeypatch.setattr(ems, "activation_summary", summary)
    monkeypatch.setattr(ems, "water_over_a_place", water)
    return asked


async def test_the_ems_activation_tools(activation: list[Any]) -> None:
    server = create_server(clients=_clients)
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        for name in ("flood_activation_summary", "flood_water"):
            annotations = tools[name].annotations
            assert annotations is not None and annotations.read_only_hint is True

        got = _data(await client.call_tool("flood_activation_summary", {"code": "emsr871"}))
        assert got["code"] == "EMSR871" and got["hazard"] == "flood"
        assert got["attribution"].startswith("Contains modified Copernicus")
        every = _data(
            await client.call_tool("flood_activation_summary", {"code": "EMSR871", "hazard": "all"})
        )
        assert every["hazard"] == "all"

        water = _data(
            await client.call_tool(
                "flood_water", {"code": "EMSR871", "lon": 16.49, "lat": 40.47, "radius_km": 3}
            )
        )
        assert water["water_share_of_observed"] == 0.1 and water["covered"] is True
        assert water["attribution"].startswith("Contains modified Copernicus")
        ring = activation[0]["coordinates"][0]
        assert activation[0]["type"] == "Polygon" and ring[0] == ring[-1]
        assert min(p[0] for p in ring) < 16.49 < max(p[0] for p in ring)

        for name, args, words in (
            ("flood_activation_summary", {"code": "EMSR871", "hazard": "fire"}, "hazard"),
            ("flood_activation_summary", {"code": "EMSRX"}, "copernicus_ems: not an activation"),
            ("flood_water", {"code": "EMSR871", "lon": 16, "lat": 40, "radius_km": 80}, "50"),
            ("flood_water", {"code": "EMSR871", "lon": 16, "lat": 40, "radius_km": 0}, "above 0"),
            ("flood_water", {"code": "nope", "lon": 16, "lat": 40}, "not an activation code"),
        ):
            bad = await client.call_tool(name, args)
            assert bad.is_error and words in bad.content[0].text, (name, args)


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
