"""The one MCP server of the project: the open-data libraries as tools for an assistant.

The libraries have no servers of their own: they handle data. This server
gives an assistant their readings, through :mod:`limen_core.evidence`, the one
place where the project reaches them. An application adds its own tools (its
assessments, its alerts) with ``extra_tools``.

Every answer names its source and the time of the data. The instructions the
model receives are the rules of each library (``ANSWER_RULES``), joined: the
model words the answer, it does not compute it.

Needs the ``mcp`` extra. ``limen-agents-mcp`` serves on standard input and output;
``limen-agents-mcp --http`` on ``127.0.0.1``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from typing import Any

from limen_core.evidence import READINGS, Ask, Cell, Clients, gather, plan, render
from mcp.server.extension import Extension
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from limen_agents.checks import unknown_numbers

log = logging.getLogger(__name__)

#: Every tool here reads open data on the network and changes nothing.
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)
#: A tool of the application that changes its state (runs a job, writes a table).
WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)


@dataclass(frozen=True)
class Tool:
    """An application tool with its own name or annotations.

    A bare function in ``extra_tools`` is read-only and named after itself;
    wrap it in ``Tool`` when it writes (``annotations=WRITES``) or when the
    name the clients know differs from the function's.
    """

    fn: Callable[..., Any]
    name: str | None = None
    annotations: ToolAnnotations = field(default_factory=lambda: READ_ONLY)


HTTP_PORT = 8790

HEADER = """\
Limen's tools on the open data of Italy: radar rain (DPC), landslides (ISPRA),
earthquakes (INGV), fire danger (EFFIS), fires seen from space (NASA FIRMS),
river discharge (GloFAS, Copernicus), flood activations (Copernicus EMS Rapid
Mapping), ground motion (EGMS, Copernicus).

Rules for whoever answers with these tools:

- Every number you give must come from a tool result. Do not estimate, add up
  or extrapolate numbers yourself. check_numbers says which numbers of a text
  are not in the results; where a source's rules below name a check function
  of its library, use check_numbers.
- null means not measured, never zero.
- Nothing here is an alert. The official alert is the criticality bulletin of
  the Civil Protection and of the Region; for danger to people, point to 112.

The rules of each source follow.
"""


def default_instructions() -> str:
    """The header and the ``ANSWER_RULES`` of every library the tools read."""
    from copernicus_ems.facts import ANSWER_RULES as EMS
    from dpc_radar.facts import ANSWER_RULES as RADAR
    from effis_client import ANSWER_RULES as EFFIS
    from egms_client import ANSWER_RULES as EGMS
    from firms_client import ANSWER_RULES as FIRMS
    from glofas_ewds import ANSWER_RULES as GLOFAS
    from ingv_shakemap import ANSWER_RULES as INGV
    from ispra_idrogeo import ANSWER_RULES as ISPRA

    return "\n\n".join([HEADER, RADAR, ISPRA, INGV, EFFIS, FIRMS, GLOFAS, EMS, EGMS])


def _errors() -> tuple[type[BaseException], ...]:
    """The exceptions that are a refusal, an outage or a source not set up, not a bug."""
    import httpx
    from copernicus_ems import EmsError
    from dpc_radar import DpcRadarError
    from effis_client import EffisError
    from egms_client import EgmsError
    from firms_client import FirmsError
    from glofas_ewds import GlofasEwdsError
    from ingv_shakemap import IngvError
    from ispra_idrogeo import IdrogeoError
    from limen_core.evidence import SourceNotConfiguredError

    return (
        ValueError,
        TimeoutError,
        httpx.HTTPError,
        SourceNotConfiguredError,
        DpcRadarError,
        EffisError,
        FirmsError,
        IngvError,
        IdrogeoError,
        GlofasEwdsError,
        EmsError,
        EgmsError,
    )


def _point(lon: float, lat: float) -> Cell:
    return Cell("point", lon, lat)


def _day(text: str | None) -> datetime:
    if text is None:
        return datetime.now(UTC)
    try:
        return datetime.combine(date.fromisoformat(text), time(12), tzinfo=UTC)
    except ValueError as exc:
        raise ValueError(f"a day is YYYY-MM-DD, not {text!r}") from exc


def create_server(
    *,
    clients: Callable[[], Clients] = Clients,
    extra_tools: Sequence[Callable[..., Any] | Tool] = (),
    name: str = "limen",
    instructions: str | None = None,
    evidence_tools: bool = True,
    extensions: Sequence[Extension] = (),
    title: str = "Limen: open data on hazards in Italy",
) -> MCPServer[Any]:
    """The server, with the library tools and ``extra_tools``.

    ``instructions`` replaces the default ones (:func:`default_instructions`).
    ``evidence_tools=False`` leaves out the eleven tools on the open data, and
    opens no client: the server is then only the application's tools.
    ``extensions`` are MCP extensions (SEP-2133), such as new request methods.
    """
    from limen_agents import __version__

    state: dict[str, Clients] = {}
    refusals = _errors()

    @asynccontextmanager
    async def lifespan(_: MCPServer[Any]) -> AsyncIterator[None]:
        if not evidence_tools:
            yield
            return
        async with clients() as opened:
            state["clients"] = opened
            try:
                yield
            finally:
                state.pop("clients", None)

    async def own() -> Clients:
        found = state.get("clients")
        if found is None:  # called outside the lifespan, as in tests
            found = clients()
            state["clients"] = found
        return found

    async def read(reading: str, ask: Ask) -> Any:
        try:
            _, answer = await READINGS[reading].run(await own(), ask)
        except refusals as exc:
            raise ToolError(f"{READINGS[reading].source}: {exc}") from exc
        return answer

    server: MCPServer[Any] = MCPServer(
        name=name,
        title=title,
        instructions=default_instructions() if instructions is None else instructions,
        website_url="https://agentengineering.it/limen-agents/",
        version=__version__,
        lifespan=lifespan,
        extensions=list(extensions),
    )

    async def rain_at(lon: float, lat: float, hours: int = 24) -> dict[str, Any]:
        """The radar rain of the last 1, 3, 6, 12 or 24 hours at a point, in mm (DPC).

        With the frame it was read from and how far the radar is trusted there.
        """
        result: dict[str, Any] = await read(
            "radar_rain",
            Ask("radar_rain", datetime.now(UTC), {"hours": hours}, cell=_point(lon, lat)),
        )
        return result

    async def storms_now(west: float, south: float, east: float, north: float) -> dict[str, Any]:
        """The storms raining now in a box (10 mm/h or more), heaviest first (DPC radar)."""
        result: dict[str, Any] = await read(
            "radar_storms",
            Ask("radar_storms", datetime.now(UTC), bbox=(west, south, east, north)),
        )
        return result

    async def landslides_near(
        lat: float, lon: float, radius_m: float = 1000, limit: int = 5
    ) -> dict[str, Any]:
        """The landslides of the ISPRA IFFI inventory within ``radius_m`` of a point.

        ``radius_m`` is at most 5,000.
        """
        result: dict[str, Any] = await read(
            "landslides_near",
            Ask(
                "landslides_near",
                datetime.now(UTC),
                {"radius_m": radius_m, "limit": limit},
                cell=_point(lon, lat),
            ),
        )
        return result

    async def earthquakes_near(
        longitude: float,
        latitude: float,
        days: int = 30,
        min_magnitude: float = 4.0,
        within_km: float = 50,
        limit: int = 2,
    ) -> dict[str, Any]:
        """The strongest earthquakes of the last ``days`` around a point and what it felt (INGV).

        Each ShakeMap read weighs 5-18 MB: keep ``limit`` small.
        """
        params = {
            "days": days,
            "min_magnitude": min_magnitude,
            "within_km": within_km,
            "limit": limit,
        }
        result: dict[str, Any] = await read(
            "earthquakes",
            Ask("earthquakes", datetime.now(UTC), params, cell=_point(longitude, latitude)),
        )
        return result

    async def fire_danger(lon: float, lat: float, day: str | None = None) -> dict[str, Any]:
        """The official EFFIS fire danger at a point, on ``day`` (YYYY-MM-DD) and the two after."""
        try:
            at = _day(day)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        result: dict[str, Any] = await read(
            "fire_danger", Ask("fire_danger", at, cell=_point(lon, lat))
        )
        return result

    async def fires_in_area(
        west: float,
        south: float,
        east: float,
        north: float,
        year: int | None = None,
        country: str = "Italy",
    ) -> dict[str, Any]:
        """The fires NASA FIRMS saw in a box over a year of its archive (no key needed)."""
        at = datetime(year, 7, 1, tzinfo=UTC) if year else datetime.now(UTC)
        result: dict[str, Any] = await read(
            "fires_in_area",
            Ask("fires_in_area", at, {"country": country}, bbox=(west, south, east, north)),
        )
        return result

    async def river_discharge(lon: float, lat: float, within_km: float = 10) -> dict[str, Any]:
        """The GloFAS river discharge of the place stored nearest a point (glofas-ewds).

        The place's river and how far to trust it, the last day of discharge
        against its history, the forecast peak and its return period. Read from
        the GloFAS store on this machine, filled beforehand with ``glofas-ewds``;
        an error when no place is stored within ``within_km``.
        """
        result: dict[str, Any] = await read(
            "river_discharge",
            Ask(
                "river_discharge",
                datetime.now(UTC),
                {"within_km": within_km},
                cell=_point(lon, lat),
            ),
        )
        return result

    async def flood_activations(
        country: str = "Italy",
        days: int = 30,
        until: str | None = None,
        limit: int = 5,
        categories: list[str] | None = None,
    ) -> dict[str, Any]:
        """The Copernicus EMS Rapid Mapping activations of a country, newest first.

        Those whose event falls in the ``days`` before ``until`` (YYYY-MM-DD,
        default today), in ``categories`` (default Flood and Storm: floods are
        often filed as Storm). An activation maps observed water, not a forecast.
        """
        try:
            at = _day(until)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        params: dict[str, Any] = {"country": country, "days": days, "limit": limit}
        if categories:
            params["categories"] = categories
        result: dict[str, Any] = await read(
            "flood_activations", Ask("flood_activations", at, params)
        )
        return result

    async def ground_motion(
        lon: float, lat: float, component: str = "U", release: str | None = None
    ) -> dict[str, Any]:
        """The EGMS ground velocity (mm/year) of the 100 m cell at a point, with its reliability.

        ``component`` U is vertical (negative: down), E east-west. ``release``
        defaults to the latest. Needs a CLMS service key on the server
        (``EGMS_SERVICE_KEY`` or ``EGMS_SERVICE_KEY_FILE``); the first read of
        a point downloads its tile, about 60 MB, once.
        """
        params: dict[str, Any] = {"component": component}
        if release:
            params["release"] = release
        result: dict[str, Any] = await read(
            "ground_motion",
            Ask("ground_motion", datetime.now(UTC), params, cell=_point(lon, lat)),
        )
        return result

    async def evidence(
        hazard: str,
        cells: list[dict[str, Any]],
        bbox: list[float] | None = None,
    ) -> dict[str, Any]:
        """What the sources say about some places, for ``hazard`` (landslide, flood, wildfire).

        ``cells`` are ``{"id", "lon", "lat"}``, the most important first. The
        readings are those a Limen analyst gets; failed ones are left out.
        """
        try:
            places = [Cell(str(c["id"]), float(c["lon"]), float(c["lat"])) for c in cells]
            box = (bbox[0], bbox[1], bbox[2], bbox[3]) if bbox else None
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ToolError(f"cells are {{id, lon, lat}}, bbox is [W, S, E, N]: {exc}") from exc
        found = await gather(
            plan(hazard, places, at=datetime.now(UTC), bbox=box), clients=await own()
        )
        return {
            "hazard": hazard,
            "evidence": [
                {
                    "source": e.source,
                    "reading": e.reading,
                    "arguments": dict(e.arguments),
                    "answer": e.answer,
                    "attribution": e.attribution,
                }
                for e in found
            ],
            "text": render(found),
        }

    def check_numbers(text: str, source: str) -> dict[str, Any]:
        """The numbers of ``text`` that are not in ``source``, the results it was written from."""
        missing = unknown_numbers(text, source)
        return {"not_in_the_source": missing, "faithful": not missing}

    own_tools: list[Callable[..., Any]] = [
        rain_at,
        storms_now,
        landslides_near,
        earthquakes_near,
        fire_danger,
        fires_in_area,
        river_discharge,
        flood_activations,
        ground_motion,
        evidence,
        check_numbers,
    ]
    tools = [Tool(fn) for fn in own_tools] if evidence_tools else []
    tools += [t if isinstance(t, Tool) else Tool(t) for t in extra_tools]
    for tool in tools:
        server.add_tool(tool.fn, name=tool.name, annotations=tool.annotations)
    return server


ExtraTool = Callable[..., Awaitable[Any]]


def main(argv: Sequence[str] | None = None) -> None:
    """``limen-agents-mcp``: standard input and output, or ``--http`` on 127.0.0.1."""
    parser = argparse.ArgumentParser(prog="limen-agents-mcp", description=__doc__)
    parser.add_argument("--http", action="store_true", help="serve Streamable HTTP")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=HTTP_PORT)
    args = parser.parse_args(argv)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    server = create_server()
    if args.http:  # pragma: no cover - a running server
        server.run("streamable-http", host=args.host, port=args.port)
    else:  # pragma: no cover - a running server
        server.run("stdio")


#: The old name of :func:`default_instructions`.
instructions = default_instructions

__all__ = [
    "HEADER",
    "HTTP_PORT",
    "READ_ONLY",
    "WRITES",
    "ExtraTool",
    "Tool",
    "create_server",
    "default_instructions",
    "instructions",
    "main",
]
