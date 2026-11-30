"""The readings of :mod:`limen_core.evidence` as tools a model can call.

:func:`evidence_tools` gives one :class:`~limen_agents.llm.tool_loop.LoopTool`
per reading, with a JSON Schema for its arguments and the same checks as the
MCP server's tools (:mod:`limen_agents.mcp_server`): degrees in range, a
radius of at most :data:`~limen_core.evidence.MAX_RADIUS_KM`, a ``window_days``
in :data:`MOTION_WINDOW_RANGE`, an activation code, a day as ``YYYY-MM-DD``.
Every one of them reads open data and changes nothing.

Each call runs :func:`limen_core.evidence.read_one`: its answer comes back as
a :class:`~limen_core.evidence.Evidence` (the ``payload`` of the reply), so a
caller can check numbers against what was really read.

``around`` keeps the model near the place: a point farther than
``max_distance_km`` from every given cell is refused.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from typing import Any, Literal

from limen_core.evidence import MAX_RADIUS_KM, Ask, Cell, Clients, Evidence, read_one

from limen_agents.llm.base import ToolSpec
from limen_agents.llm.tool_loop import LoopTool, ToolReply, json_text

#: The window of ground_motion_before, in days (the MCP server's).
MOTION_WINDOW_RANGE = (60, 730)
#: The widest box an area reading may take, in degrees per side.
MAX_BOX_DEG = 5.0
#: How far from the given cells a point may be, in km, by default.
MAX_DISTANCE_KM = 50.0

_CODE = re.compile(r"^EMSR\d{1,5}$")


@dataclass(frozen=True, slots=True)
class Param:
    """One argument: its JSON Schema and the check of the value the model gives."""

    name: str
    kind: Literal["number", "integer", "string"]
    description: str
    required: bool = False
    default: Any = None
    minimum: float | None = None
    maximum: float | None = None
    enum: tuple[Any, ...] = ()
    #: Above the minimum, not equal to it (a radius).
    exclusive_minimum: bool = False

    def schema(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.kind, "description": self.description}
        if self.minimum is not None:
            out["exclusiveMinimum" if self.exclusive_minimum else "minimum"] = self.minimum
        if self.maximum is not None:
            out["maximum"] = self.maximum
        if self.enum:
            out["enum"] = list(self.enum)
        if self.default is not None:
            out["default"] = self.default
        return out

    def check(self, value: Any) -> Any:
        if self.kind == "string":
            if not isinstance(value, str):
                raise ValueError(f"{self.name} is a string, not {value!r}")
        elif isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{self.name} is a number, not {value!r}")
        elif self.kind == "integer":
            if float(value) != int(value):
                raise ValueError(f"{self.name} is a whole number, not {value!r}")
            value = int(value)
        else:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{self.name} is a finite number")
        if self.enum and value not in self.enum:
            raise ValueError(f"{self.name} is one of {list(self.enum)}, not {value!r}")
        if self.minimum is not None and (
            value <= self.minimum if self.exclusive_minimum else value < self.minimum
        ):
            above = "above" if self.exclusive_minimum else "at least"
            raise ValueError(f"{self.name} is {above} {self.minimum:g}, not {value}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{self.name} is at most {self.maximum:g}, not {value}")
        return value


def _lon(name: str = "lon") -> Param:
    return Param(name, "number", "Longitude in degrees (WGS84).", True, None, -180, 180)


def _lat(name: str = "lat") -> Param:
    return Param(name, "number", "Latitude in degrees (WGS84).", True, None, -90, 90)


_BOX = (
    Param("west", "number", "West edge of the box, degrees.", True, None, -180, 180),
    Param("south", "number", "South edge of the box, degrees.", True, None, -90, 90),
    Param("east", "number", "East edge of the box, degrees.", True, None, -180, 180),
    Param("north", "number", "North edge of the box, degrees.", True, None, -90, 90),
)


def validate(params: Sequence[Param], arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments checked against ``params``, with the defaults filled in."""
    known = {p.name for p in params}
    if extra := sorted(set(arguments) - known):
        raise ValueError(f"unknown arguments {extra}; the arguments are {sorted(known)}")
    out: dict[str, Any] = {}
    for p in params:
        if arguments.get(p.name) is None:
            if p.required:
                raise ValueError(f"{p.name} is required")
            if p.default is not None:
                out[p.name] = p.default
            continue
        out[p.name] = p.check(arguments[p.name])
    return out


def schema(params: Sequence[Param]) -> dict[str, Any]:
    """The JSON Schema of an object with ``params``."""
    return {
        "type": "object",
        "properties": {p.name: p.schema() for p in params},
        "required": [p.name for p in params if p.required],
        "additionalProperties": False,
    }


def _day(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"a day is YYYY-MM-DD, not {text!r}") from exc


def _km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(min(1.0, a)))


@dataclass(frozen=True, slots=True)
class _Reading:
    """A tool over one reading: its name, description, arguments and how it asks."""

    tool: str
    reading: str
    description: str
    params: tuple[Param, ...]
    ask: Callable[[dict[str, Any], datetime], Ask]
    #: The argument names of the point, checked against ``around``.
    point: tuple[str, str] | None = ("lon", "lat")
    box: bool = False


def _cell(a: dict[str, Any], lon: str = "lon", lat: str = "lat") -> Cell:
    return Cell("point", a[lon], a[lat])


def _bbox(a: dict[str, Any]) -> tuple[float, float, float, float]:
    west, south, east, north = a["west"], a["south"], a["east"], a["north"]
    if not (west < east and south < north):
        raise ValueError("the box needs west < east and south < north")
    if east - west > MAX_BOX_DEG or north - south > MAX_BOX_DEG:
        raise ValueError(f"the box is at most {MAX_BOX_DEG:g} degrees per side")
    return west, south, east, north


def _code(a: dict[str, Any]) -> str:
    code = str(a["code"]).strip().upper()
    if not _CODE.match(code):
        raise ValueError(
            f"an activation code is EMSR and digits (from flood_activations), not {a['code']!r}"
        )
    return code


def _ground_motion_before(a: dict[str, Any], _at: datetime) -> Ask:
    on = _day(a["day"])
    params = {"day": on.isoformat(), "window_days": a["window_days"], "component": a["component"]}
    when = datetime.combine(on, time(0), tzinfo=UTC)
    return Ask("ground_motion_before", when, params, cell=_cell(a))


def _flood_activations(a: dict[str, Any], at: datetime) -> Ask:
    when = datetime.combine(_day(a["until"]), time(12), tzinfo=UTC) if a.get("until") else at
    params = {"country": a["country"], "days": a["days"], "limit": a["limit"]}
    return Ask("flood_activations", when, params)


def _fire_danger(a: dict[str, Any], at: datetime) -> Ask:
    when = datetime.combine(_day(a["day"]), time(12), tzinfo=UTC) if a.get("day") else at
    return Ask("fire_danger", when, cell=_cell(a))


def _fires_in_area(a: dict[str, Any], at: datetime) -> Ask:
    when = datetime(a["year"], 7, 1, tzinfo=UTC) if a.get("year") else at
    return Ask("fires_in_area", when, {"country": a["country"], "top_events": 3}, bbox=_bbox(a))


_DAY = "A day, YYYY-MM-DD."

#: Every tool, by name: one reading of limen-core each.
READING_TOOLS: dict[str, _Reading] = {
    r.tool: r
    for r in (
        _Reading(
            "radar_rain",
            "radar_rain",
            "The radar rain of the last 1, 3, 6, 12 or 24 hours at a point, in mm (DPC radar).",
            (
                _lon(),
                _lat(),
                Param(
                    "hours", "integer", "Hours of rain summed.", default=24, enum=(1, 3, 6, 12, 24)
                ),
            ),
            lambda a, at: Ask("radar_rain", at, {"hours": a["hours"]}, cell=_cell(a)),
        ),
        _Reading(
            "radar_storms",
            "radar_storms",
            "The storms raining now in a box (10 mm/h or more), heaviest first (DPC radar).",
            _BOX,
            lambda a, at: Ask("radar_storms", at, bbox=_bbox(a)),
            point=None,
            box=True,
        ),
        _Reading(
            "landslides_near",
            "landslides_near",
            "The landslides of the ISPRA IFFI inventory within radius_m of a point.",
            (
                _lon(),
                _lat(),
                Param(
                    "radius_m",
                    "number",
                    "Radius in metres.",
                    default=1000,
                    minimum=0,
                    maximum=5000,
                    exclusive_minimum=True,
                ),
                Param(
                    "limit",
                    "integer",
                    "How many landslides at most.",
                    default=5,
                    minimum=1,
                    maximum=10,
                ),
            ),
            lambda a, at: Ask(
                "landslides_near",
                at,
                {"radius_m": a["radius_m"], "limit": a["limit"]},
                cell=_cell(a),
            ),
        ),
        _Reading(
            "earthquakes",
            "earthquakes",
            "The strongest earthquakes of the last days around a point and what it felt (INGV "
            "ShakeMap). Each ShakeMap weighs 5-18 MB: keep limit small.",
            (
                _lon(),
                _lat(),
                Param(
                    "days",
                    "integer",
                    "Days back from the valuation time.",
                    default=30,
                    minimum=1,
                    maximum=90,
                ),
                Param(
                    "min_magnitude",
                    "number",
                    "Smallest magnitude.",
                    default=4.0,
                    minimum=2.0,
                    maximum=9.0,
                ),
                Param(
                    "within_km",
                    "number",
                    "Radius in km.",
                    default=50,
                    minimum=0,
                    maximum=MAX_RADIUS_KM,
                    exclusive_minimum=True,
                ),
                Param(
                    "limit",
                    "integer",
                    "How many earthquakes at most.",
                    default=2,
                    minimum=1,
                    maximum=3,
                ),
            ),
            lambda a, at: Ask(
                "earthquakes",
                at,
                {k: a[k] for k in ("days", "min_magnitude", "within_km", "limit")},
                cell=_cell(a),
            ),
        ),
        _Reading(
            "fire_danger",
            "fire_danger",
            "The official EFFIS fire danger at a point, on a day (default: the valuation day) "
            "and the two after.",
            (_lon(), _lat(), Param("day", "string", _DAY)),
            _fire_danger,
        ),
        _Reading(
            "fires_in_area",
            "fires_in_area",
            "The fires NASA FIRMS saw in a box over a year of its archive (default: the "
            "valuation year).",
            (
                *_BOX,
                Param("year", "integer", "The year.", minimum=2001, maximum=2100),
                Param("country", "string", "The country of the archive.", default="Italy"),
            ),
            _fires_in_area,
            point=None,
            box=True,
        ),
        _Reading(
            "river_discharge",
            "river_discharge",
            "The GloFAS river discharge of the place stored nearest a point: the last day "
            "against its history, the forecast peak and its return period.",
            (
                _lon(),
                _lat(),
                Param(
                    "within_km",
                    "number",
                    "How far the stored place may be, km.",
                    default=10,
                    minimum=0,
                    maximum=MAX_RADIUS_KM,
                    exclusive_minimum=True,
                ),
            ),
            lambda a, at: Ask("river_discharge", at, {"within_km": a["within_km"]}, cell=_cell(a)),
        ),
        _Reading(
            "flood_activations",
            "flood_activations",
            "The Copernicus EMS Rapid Mapping activations of a country (Flood and Storm), "
            "newest first, in the days before a day. Each code feeds flood_activation_summary "
            "and flood_water.",
            (
                Param("country", "string", "The country.", default="Italy"),
                Param("days", "integer", "Days before until.", default=30, minimum=1, maximum=365),
                Param("until", "string", _DAY + " Default: the valuation day."),
                Param(
                    "limit",
                    "integer",
                    "How many activations at most.",
                    default=5,
                    minimum=1,
                    maximum=10,
                ),
            ),
            _flood_activations,
            point=None,
        ),
        _Reading(
            "flood_activation_summary",
            "flood_activation_summary",
            "What one Copernicus EMS activation observed, per product and per area. Products "
            "of one area are successive views: never add them up.",
            (
                Param("code", "string", "The activation code (EMSR and digits).", required=True),
                Param(
                    "hazard",
                    "string",
                    "Which products.",
                    default="flood",
                    enum=("flood", "landslide", "all"),
                ),
            ),
            lambda a, at: Ask(
                "flood_activation_summary", at, {"code": _code(a), "hazard": a["hazard"]}
            ),
            point=None,
        ),
        _Reading(
            "flood_water",
            "flood_water_over_place",
            "The water one Copernicus EMS activation observed within radius_km of a point. "
            "water_share_of_observed is a share of the OBSERVED part; covered false means "
            "nothing is known, not no water.",
            (
                Param("code", "string", "The activation code (EMSR and digits).", required=True),
                _lon(),
                _lat(),
                Param(
                    "radius_km",
                    "number",
                    "Radius in km.",
                    default=3,
                    minimum=0,
                    maximum=MAX_RADIUS_KM,
                    exclusive_minimum=True,
                ),
            ),
            lambda a, at: Ask(
                "flood_water_over_place",
                at,
                {"code": _code(a), "radius_km": a["radius_km"]},
                cell=_cell(a),
            ),
        ),
        _Reading(
            "ground_motion",
            "ground_motion",
            "The EGMS ground velocity (mm/year) of the 100 m cell at a point, with its "
            "reliability. U is vertical (negative: down), E east-west.",
            (
                _lon(),
                _lat(),
                Param("component", "string", "U or E.", default="U", enum=("U", "E")),
            ),
            lambda a, at: Ask("ground_motion", at, {"component": a["component"]}, cell=_cell(a)),
        ),
        _Reading(
            "ground_motion_before",
            "ground_motion_before",
            "How the ground of the 1 km cell around a point moved before a day (EGMS series): "
            "a description of the past, not an alert nor a forecast. Null is not measured.",
            (
                _lon(),
                _lat(),
                Param("day", "string", _DAY, required=True),
                Param(
                    "window_days",
                    "integer",
                    "Days of the window before the day.",
                    default=180,
                    minimum=MOTION_WINDOW_RANGE[0],
                    maximum=MOTION_WINDOW_RANGE[1],
                ),
                Param("component", "string", "U or E.", default="U", enum=("U", "E")),
            ),
            _ground_motion_before,
        ),
    )
}

#: The tools an analyst of each hazard gets by default.
DEFAULT_TOOLS: dict[str, tuple[str, ...]] = {
    "landslide": ("radar_rain", "landslides_near", "earthquakes", "ground_motion"),
    "flood": (
        "radar_rain",
        "radar_storms",
        "river_discharge",
        "flood_activations",
        "flood_activation_summary",
        "flood_water",
    ),
    "wildfire": ("fire_danger", "fires_in_area"),
}


@dataclass
class EvidenceToolbox:
    """The tools over the readings, sharing one :class:`~limen_core.evidence.Clients`.

    ``at`` is the time the readings are of (the valuation time). ``around``
    and ``max_distance_km`` keep the points near the cells; empty, any point
    goes.
    """

    clients: Clients
    at: datetime
    names: Sequence[str] = tuple(READING_TOOLS)
    around: Sequence[Cell] = ()
    max_distance_km: float = MAX_DISTANCE_KM
    read: list[Evidence] = field(default_factory=list)

    def __post_init__(self) -> None:
        if unknown := [n for n in self.names if n not in READING_TOOLS]:
            raise ValueError(f"unknown tools {unknown}; the tools are {sorted(READING_TOOLS)}")

    def _near(self, lon: float, lat: float) -> None:
        if not self.around:
            return
        nearest = min(_km(lon, lat, c.lon, c.lat) for c in self.around)
        if nearest > self.max_distance_km:
            raise ValueError(
                f"the point is {nearest:.0f} km from the cells: read within "
                f"{self.max_distance_km:g} km of them"
            )

    def _box_near(self, box: tuple[float, float, float, float]) -> None:
        if not self.around:
            return
        west, south, east, north = box
        self._near((west + east) / 2, (south + north) / 2)

    def tool(self, name: str) -> LoopTool:
        spec = READING_TOOLS[name]

        async def run(arguments: Mapping[str, Any]) -> ToolReply:
            args = validate(spec.params, arguments)
            ask = spec.ask(args, self.at)
            if spec.point is not None:
                self._near(args[spec.point[0]], args[spec.point[1]])
            if spec.box and ask.bbox is not None:
                self._box_near(ask.bbox)
            found = await read_one(spec.reading, ask, clients=self.clients)
            self.read.append(found)
            return ToolReply(
                json_text(
                    {
                        "reading": found.reading,
                        "arguments": dict(found.arguments),
                        "answer": found.answer,
                    }
                ),
                payload=found,
                source=found.source,
                attribution=found.attribution,
            )

        return LoopTool(ToolSpec(spec.tool, spec.description, schema(spec.params)), run)

    def tools(self) -> list[LoopTool]:
        return [self.tool(n) for n in self.names]


def evidence_tools(
    clients: Clients,
    *,
    at: datetime | None = None,
    names: Sequence[str] | None = None,
    around: Sequence[Cell] = (),
    max_distance_km: float = MAX_DISTANCE_KM,
) -> list[LoopTool]:
    """The tools ``names`` (default: all of :data:`READING_TOOLS`) over ``clients``."""
    return EvidenceToolbox(
        clients,
        at or datetime.now(UTC),
        tuple(READING_TOOLS) if names is None else tuple(names),
        tuple(around),
        max_distance_km,
    ).tools()


__all__ = [
    "DEFAULT_TOOLS",
    "MAX_BOX_DEG",
    "MAX_DISTANCE_KM",
    "MOTION_WINDOW_RANGE",
    "READING_TOOLS",
    "EvidenceToolbox",
    "Param",
    "evidence_tools",
    "schema",
    "validate",
]
