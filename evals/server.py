"""The server the eval talks to: the project's one MCP server, with the ISPRA readings added.

``limen_agents.mcp_server.create_server`` exposes the evidence tools
(``landslides_near``, ``check_numbers`` and the other sources), not every
reading of ``ispra_idrogeo.facts``. The eval's questions need those readings
(an area's risk, its IFFI counts, a ranking, a point's hazard class), so the
eval adds them as ``extra_tools``: thin wrappers over the library's functions,
one IdroGEO client shared with the evidence tools. They live here, not in the
package: the library ships no ISPRA tools of its own.

Left out, as in the old eval: ``download_dataset`` (up to 1.2 GB) and the
warehouse (``warehouse_schema``, ``warehouse_sql``), which the eval machine has
not synced. ``landslides_near`` is the server's own.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import date, datetime
from typing import Any, Literal

from ispra_idrogeo import IdrogeoError
from ispra_idrogeo import facts as ispra
from limen_core.evidence import Clients
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from limen_agents.mcp_server import create_server

AreaLevel = Literal["regioni", "province", "comuni"]
Level = Literal["italia", "regioni", "province", "comuni"]

#: The tools the eval adds to the server, by name.
ISPRA_TOOLS = (
    "find_area",
    "area_risk",
    "area_landslides",
    "rank_areas",
    "compare_areas",
    "landslide_record",
    "search_landslides",
    "search_events",
    "monitoring_sites",
    "webcams",
    "code_list",
    "hazard_at",
    "data_freshness",
    "data_reliability",
    "check_answer",
    "dataset_catalogue",
)


def ispra_tools(clients: Clients) -> list[Callable[..., Any]]:
    """The ``ispra_idrogeo.facts`` functions as tools, reading through ``clients``."""
    areas: dict[str, list[dict[str, Any]]] = {}

    async def call(read: Callable[[Any], Awaitable[Any]]) -> dict[str, Any]:
        try:
            found: dict[str, Any] = dict(await read(await clients.get("idrogeo")))
        except (ValueError, IdrogeoError) as exc:
            raise ToolError(f"ISPRA IdroGEO: {exc}") from exc
        return found

    async def find_area(name: str, level: AreaLevel = "comuni") -> dict[str, Any]:
        """ISTAT code of a region, province or municipality from (part of) its name."""
        return await call(lambda i: ispra.find_area(i, name, level, areas=areas))

    async def area_risk(level: Level, code: int | None = None) -> dict[str, Any]:
        """Hazard and exposure indicators of Italy or one area (ISTAT code).

        Keys: ar_* areas (km², *_p in %), pop_* residents, fam_* families, ed_*
        buildings, im_* businesses, bbcc_* cultural heritage; *_fr_* landslide
        hazard P1-P4/AA, *_idr_* flood hazard P1-P3.
        """
        return await call(lambda i: ispra.area_risk(i, level, code))

    async def area_landslides(level: Level, code: int | None = None) -> dict[str, Any]:
        """IFFI counts of Italy or one area: landslides by type (labelled), events, monitoring."""
        return await call(lambda i: ispra.area_landslides(i, level, code))

    async def rank_areas(
        indicator: str,
        level: AreaLevel = "comuni",
        region: int | None = None,
        province: int | None = None,
        top: int = 10,
        lowest: bool = False,
        summary: Literal["pir", "iffi"] = "pir",
    ) -> dict[str, Any]:
        """The areas with the highest (or lowest) value of one indicator.

        ``indicator`` is a key of area_risk (summary "pir", e.g. popfrp3p4p) or
        of area_landslides ("iffi", e.g. frane_totali); ``region`` / ``province``
        (ISTAT codes) keep only the areas inside them; ``top`` is 1 to 100.
        """
        return await call(
            lambda i: ispra.rank_areas(
                i,
                indicator,
                level,
                region=region,
                province=province,
                top=top,
                lowest=lowest,
                summary=summary,
            )
        )

    async def compare_areas(
        level: Level, codes: list[int], indicators: list[str] | None = None
    ) -> dict[str, Any]:
        """Hazard and exposure indicators of 1 to 20 areas of one level, side by side."""
        return await call(lambda i: ispra.compare_areas(i, level, codes, indicators))

    async def landslide_record(id_frana: str) -> dict[str, Any]:
        """The full record of one IFFI landslide, codes decoded, geometry left out."""
        return await call(lambda i: ispra.landslide_record(i, id_frana))

    async def search_landslides(
        movement: int | None = None,
        activity: list[int] | None = None,
        region: int | None = None,
        province: int | None = None,
        municipality: int | None = None,
        modified_since: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """IFFI landslides by movement code, activity codes, area or change time (ISO).

        Activity: 100 active, 200 dormant, 300 stabilised, 400 relict. For an
        area's totals area_landslides is instant. ``limit`` is 1 to 1000.
        """
        since = _when(modified_since)
        return await call(
            lambda i: ispra.search_landslides(
                i,
                movement=movement,
                activity=activity,
                region=region,
                province=province,
                municipality=municipality,
                modified_since=since,
                limit=limit,
            )
        )

    async def search_events(
        region: int | None = None,
        province: int | None = None,
        municipality: int | None = None,
        movement: int | None = None,
        start: str | None = None,
        end: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Dated landslide events by area (ISTAT codes), movement and dates (YYYY-MM-DD).

        ``start`` is included, ``end`` excluded; ``limit`` is 1 to 1000.
        """
        first, last = _day(start), _day(end)
        return await call(
            lambda i: ispra.search_events(
                i,
                region=region,
                province=province,
                municipality=municipality,
                movement=movement,
                start=first,
                end=last,
                limit=limit,
            )
        )

    async def monitoring_sites(
        region: int | None = None,
        province: int | None = None,
        municipality: int | None = None,
        active: bool | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Landslide monitoring sites by area (ISTAT codes) and whether active."""
        return await call(
            lambda i: ispra.monitoring_sites(
                i,
                region=region,
                province=province,
                municipality=municipality,
                active=active,
                limit=limit,
            )
        )

    async def webcams(region: int | None = None) -> dict[str, Any]:
        """Webcams pointed at landslides (geom in EPSG:3857 metres)."""
        return await call(lambda i: ispra.webcams(i, region))

    async def code_list(name: str, lang: Literal["it", "en"] = "en") -> dict[str, Any]:
        """One IdroGEO code list as {code: label}, e.g. tipo_movimento, cause."""
        return await call(lambda i: ispra.code_list(i, name, lang))

    async def hazard_at(lat: float, lon: float, lithology: bool = False) -> dict[str, Any]:
        """Landslide and flood hazard of a point (WGS 84), with municipality and slope.

        landslide: PAI class P4 very high, P3 high, P2 medium, P1 moderate, AA
        attention area, null outside. flood: P3 high probability, P2 medium, P1
        low. ``lithology`` adds the rock type but takes ~16 s longer.
        """
        return await call(lambda i: ispra.hazard_at(i, lat, lon, lithology=lithology))

    async def data_freshness() -> dict[str, Any]:
        """When ISPRA last changed each published file: date, age in days and size."""
        return await call(ispra.data_freshness)

    def data_reliability(level: AreaLevel, code: int) -> dict[str, Any]:
        """How far the IFFI inventory and the dated events can be trusted in one area."""
        try:
            return dict(ispra.data_reliability(level, code))
        except (ValueError, KeyError) as exc:
            raise ToolError(f"ISPRA IdroGEO: {exc}") from exc

    def check_answer(text: str, facts: Any, question: str = "") -> dict[str, Any]:
        """The numbers of a draft answer that the results do not back.

        ``facts``: the results the draft was written from. ``unmatched``:
        numbers that match nothing; ``misquoted``: numbers said of a known
        indicator that do not match it; ``ok`` when both are empty.
        """
        return dict(ispra.check_answer(text, facts, question))

    def dataset_catalogue() -> dict[str, Any]:
        """The ISPRA layers, mosaics and area names, with their licences."""
        return ispra.dataset_catalogue()

    return [
        find_area,
        area_risk,
        area_landslides,
        rank_areas,
        compare_areas,
        landslide_record,
        search_landslides,
        search_events,
        monitoring_sites,
        webcams,
        code_list,
        hazard_at,
        data_freshness,
        data_reliability,
        check_answer,
        dataset_catalogue,
    ]


def eval_server(clients: Clients | None = None) -> MCPServer[Any]:
    """``create_server`` with its own instructions and tools, plus the ISPRA readings.

    One :class:`~limen_core.evidence.Clients` serves both: the server opens it
    and closes it with the session.
    """
    opened = clients if clients is not None else Clients()
    return create_server(clients=lambda: opened, extra_tools=ispra_tools(opened))


def _day(text: str | None) -> date | None:
    if text is None:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ToolError(f"a day is YYYY-MM-DD, not {text!r}") from exc


def _when(text: str | None) -> datetime | None:
    if text is None:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:
        raise ToolError(f"a time is ISO 8601, not {text!r}") from exc
