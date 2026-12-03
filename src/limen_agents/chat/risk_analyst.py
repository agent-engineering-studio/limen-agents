"""RiskAnalyst ChatAgent — structured JSON output validated by Pydantic.

Behaviour:

1. Render the engine's :class:`AggregateAssessment` into a compact user
   message, followed by the evidence the libraries give on the top cells
   (:mod:`limen_core.evidence`) when there is any.
2. Call the underlying :class:`ChatClient` with ``response_format="json_object"``.
3. Validate the response against :class:`RiskAnalysis`.
4. On invalid JSON, send the parser error back to the model with a
   single "repair" retry.
5. On a second failure, log and return a **neutral fallback**
   (low-confidence analysis on the hazard's background driver, 24h window)
   so the workflow keeps running.

**The tool path** (``use_tools=True``, off by default). When the client is a
:class:`~limen_agents.llm.base.ToolChatClient` (Anthropic, OpenAI, Azure) and
the cells' centroids are given, the model chooses the readings itself: the
tools of :mod:`limen_agents.evidence_tools` around the top cells, in a loop
bounded by :class:`~limen_agents.llm.tool_loop.ToolLoopLimits`. Its answer is
the same :class:`RiskAnalysis`. If the client cannot call tools, or the loop
fails, times out or ends without a valid JSON, the analyst takes the path
above with the evidence it was given (or the one its ``evidence`` callable
gathers) plus what the tools read. :meth:`RiskAnalystAgent.analyse_traced`
says which path ran, what was read and which numbers are not grounded.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache
from typing import Literal

import structlog
from limen_core.evidence import BBox, Cell, Clients, Evidence, Gathered, MissingReading, render
from limen_core.models.context import AggregateAssessment, CellRiskRecord
from limen_core.models.hazard import DEFAULT_HAZARD, HazardType
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from limen_agents.chat.registry import prompt_file, read_prompt
from limen_agents.checks import allowed_numbers_from_text, evaluate_briefing
from limen_agents.evidence_tools import DEFAULT_TOOLS, MAX_DISTANCE_KM, EvidenceToolbox
from limen_agents.llm.base import ChatClient, ChatMessage, ToolChatClient
from limen_agents.llm.tool_loop import ToolLoopError, ToolLoopLimits, run_tool_loop

log = structlog.get_logger(__name__)


@cache
def _load_system_prompt(hazard: HazardType = DEFAULT_HAZARD) -> str:
    """The prompt of the hazard: each hazard has its own causes."""
    name = prompt_file("risk_analyst", hazard) or prompt_file("risk_analyst", DEFAULT_HAZARD)
    assert name is not None
    return read_prompt(name)


class RiskAnalysis(BaseModel):
    """Structured output schema for :class:`RiskAnalystAgent`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The causes of each hazard: the first five are landslide ones, then
    # flood (rain, river, ground) and wildfire (weather, fuel, slope). A
    # hazard uses only its own, and its prompt lists only those.
    driver: Literal[
        "static_susceptibility",
        "meteo_trigger",
        "seismic_event",
        "post_fire_destabilization",
        "human_activity",
        "pluvial_rain",
        "river_discharge",
        "hydraulic_susceptibility",
        "fire_weather",
        "fuel_load",
        "terrain_slope",
    ]
    anomalies: list[str] = Field(default_factory=list)
    attention_window_hours: Literal[12, 24, 48, 72]
    confidence: float = Field(..., ge=0.0, le=1.0)


def _summarise_for_prompt(a: AggregateAssessment) -> str:
    def _components(cell: CellRiskRecord) -> str:
        return " ".join(
            f"{name.lower()}={value:.3f}" for name, value in cell.breakdown.components().items()
        )

    top_lines = [
        f"  - cell={c.cell_id} score={c.score:.3f} level={c.level.value} " + _components(c)
        for c in a.top_cells[:5]
    ]
    return (
        f"AOI: {a.aoi_id}\n"
        f"Hazard: {a.hazard_type.value}\n"
        f"Horizon: {a.horizon}\n"
        f"Model version: {a.model_version}\n"
        f"Cells scored: {a.n_cells}\n"
        f"High-or-above cells: {a.cells_high_or_above}\n"
        f"Cells by level: {json.dumps(a.cells_by_level)}\n"
        f"Top cells:\n" + "\n".join(top_lines)
    )


#: The "background" cause of each hazard, the one of the neutral fallback.
_NEUTRAL_DRIVER: dict[HazardType, str] = {
    HazardType.LANDSLIDE: "static_susceptibility",
    HazardType.FLOOD: "hydraulic_susceptibility",
    HazardType.WILDFIRE: "fuel_load",
}


def _neutral_fallback(reason: str, hazard: HazardType = DEFAULT_HAZARD) -> RiskAnalysis:
    # `llm.fallback` is the single event that says "the engine did not answer
    # and the deterministic path took over". Always a warning, never info: it
    # is how a broken engine is told apart from a working one, and a run that
    # emits it produced a *degraded* analysis while otherwise looking normal.
    log.warning("llm.fallback", role=RiskAnalystAgent.role_name, reason=reason)
    return RiskAnalysis.model_validate(
        {
            "driver": _NEUTRAL_DRIVER.get(hazard, "static_susceptibility"),
            "anomalies": [f"LLM fallback: {reason}"],
            "attention_window_hours": 24,
            "confidence": 0.30,
        }
    )


def analyst_message(
    assessment: AggregateAssessment,
    evidence: Sequence[Evidence] = (),
    missing: Sequence[MissingReading] = (),
) -> str:
    """The message the analyst receives: the summary and, if any, the evidence.

    The readings in ``missing`` were asked and not answered: they are listed
    as not read, so the model does not take a silent source for one that
    found nothing.
    """
    text = _summarise_for_prompt(assessment)
    if block := render(evidence, missing):
        text += "\n\n" + block
    return text


def ungrounded_numbers(
    analysis: RiskAnalysis,
    assessment: AggregateAssessment,
    evidence: Sequence[Evidence] = (),
    missing: Sequence[MissingReading] = (),
) -> list[str]:
    """The numbers of the anomalies that are not in the message received.

    The same deterministic check as the stories: a figure written down must
    come from the data, that is from the engine's summary or from one of the
    pieces of evidence.
    """
    text = " ".join(analysis.anomalies)
    result = evaluate_briefing(
        text,
        allowed_numbers=allowed_numbers_from_text(analyst_message(assessment, evidence, missing)),
        min_words=0,
        max_words=10**9,
    )
    return list(result.unknown_numbers)


#: The prompt the tool path adds to the hazard's own (a separate file).
TOOLS_PROMPT = "risk_analyst.strumenti.it.md"

#: The evidence an analyst is given: read already, or read only if needed. A
#: :class:`~limen_core.evidence.Gathered` also carries the readings that failed.
EvidenceSource = (
    Sequence[Evidence] | Gathered | Callable[[], Awaitable[Sequence[Evidence] | Gathered]]
)


def _split(
    found: Sequence[Evidence] | Gathered,
) -> tuple[tuple[Evidence, ...], tuple[MissingReading, ...]]:
    """The evidence and the readings that failed, from a list or a ``Gathered``."""
    if isinstance(found, Gathered):
        return tuple(found.evidence), tuple(found.missing)
    return tuple(found), ()


@dataclass(frozen=True)
class AnalystRun:
    """One analysis and how it was made.

    ``path`` is ``"evidence"`` (the evidence given) or ``"tools"`` (the model
    chose its readings). ``evidence`` is what the analysis may quote: the one
    given plus what the tools read. ``fallback_reason`` says why the tool path,
    when asked, did not give the answer. ``ungrounded`` are the numbers of the
    anomalies found neither in the summary nor in ``evidence``.
    """

    analysis: RiskAnalysis
    path: Literal["evidence", "tools"]
    evidence: tuple[Evidence, ...] = ()
    tool_calls: int = 0
    tool_errors: int = 0
    fallback_reason: str | None = None
    ungrounded: tuple[str, ...] = field(default=())
    #: The readings asked and not answered, shown to the model as not read.
    missing: tuple[MissingReading, ...] = field(default=())


def tool_message(
    assessment: AggregateAssessment,
    evidence: Sequence[Evidence],
    cells: Sequence[Cell],
    at: datetime,
    bbox: BBox | None,
    missing: Sequence[MissingReading] = (),
) -> str:
    """The analyst's message on the tool path: the usual one, the centroids and the time."""
    lines = [
        analyst_message(assessment, evidence, missing),
        "",
        "Top cells (centroid, degrees WGS84):",
    ]
    lines += [f"  - cell={c.id} lon={c.lon:.5f} lat={c.lat:.5f}" for c in cells]
    if bbox is not None:
        west, south, east, north = bbox
        lines.append(
            f"Area box: west={west:.4f} south={south:.4f} east={east:.4f} north={north:.4f}"
        )
    lines.append(f"Valuation time: {at.isoformat()}")
    return "\n".join(lines)


class RiskAnalystAgent:
    """ChatAgent producing a validated :class:`RiskAnalysis`.

    ``use_tools`` (default off) lets a client that can call tools choose its
    readings; the other arguments shape that path only:

    * ``tool_limits``: rounds, calls and timeouts of the loop;
    * ``tools``: the tool names per hazard (default :data:`DEFAULT_TOOLS`);
    * ``clients``: builds the library clients the tools share (default
      limen-core's), opened for one analysis and closed after it;
    * ``max_cells``: how many top cells the message lists;
    * ``max_distance_km``: how far from those cells a point may be read;
    * ``max_tokens``: the cap of each model call (default the client's).
    """

    role_name = "RiskAnalyst"

    def __init__(
        self,
        client: ChatClient,
        *,
        use_tools: bool = False,
        tool_limits: ToolLoopLimits | None = None,
        tools: Mapping[str, Sequence[str]] | None = None,
        clients: Callable[[], Clients] | None = None,
        max_cells: int = 3,
        max_distance_km: float = MAX_DISTANCE_KM,
        max_tokens: int | None = None,
    ) -> None:
        self._client = client
        self._use_tools = use_tools
        self._limits = tool_limits or ToolLoopLimits()
        self._tools = dict(DEFAULT_TOOLS if tools is None else tools)
        self._clients = clients or Clients
        self._max_cells = max_cells
        self._max_distance_km = max_distance_km
        self._max_tokens = max_tokens

    @property
    def tools_available(self) -> bool:
        """True when the tool path is on and the client can call tools."""
        return self._use_tools and isinstance(self._client, ToolChatClient)

    async def analyse(
        self,
        assessment: AggregateAssessment,
        evidence: EvidenceSource = (),
        *,
        cells: Sequence[Cell] = (),
        at: datetime | None = None,
        bbox: BBox | None = None,
    ) -> RiskAnalysis:
        """The analysis; with ``use_tools`` off, exactly the path of 0.5.0.

        ``cells`` (the top cells with their centroids), ``at`` and ``bbox``
        serve the tool path only.
        """
        if not self._use_tools and not callable(evidence):
            return await self._with_evidence(assessment, *_split(evidence))
        run = await self.analyse_traced(assessment, evidence, cells=cells, at=at, bbox=bbox)
        return run.analysis

    async def analyse_traced(
        self,
        assessment: AggregateAssessment,
        evidence: EvidenceSource = (),
        *,
        cells: Sequence[Cell] = (),
        at: datetime | None = None,
        bbox: BBox | None = None,
    ) -> AnalystRun:
        """The analysis with its path, the evidence it may quote and its ungrounded numbers."""
        given: tuple[Evidence, ...] = ()
        missing: tuple[MissingReading, ...] = ()
        if not callable(evidence):
            given, missing = _split(evidence)
        reason: str | None = None
        read: tuple[Evidence, ...] = ()
        calls = errors = 0
        if self._use_tools:
            reason = self._why_not_tools(assessment, cells, bbox)
            if reason is None:
                outcome = await self._with_tools(
                    assessment, given, cells, at or assessment.valuation_time, bbox, missing
                )
                if isinstance(outcome, AnalystRun):
                    return outcome
                reason, read, calls, errors = outcome
            log.warning("risk_analyst.tools_fallback", reason=reason, read=len(read))
        if callable(evidence):
            given, missing = _split(await evidence())
        used = (*given, *read)
        analysis = await self._with_evidence(assessment, used, missing)
        return AnalystRun(
            analysis,
            "evidence",
            used,
            calls,
            errors,
            reason,
            tuple(ungrounded_numbers(analysis, assessment, used, missing)),
            missing,
        )

    def _why_not_tools(
        self, assessment: AggregateAssessment, cells: Sequence[Cell], bbox: BBox | None
    ) -> str | None:
        if not isinstance(self._client, ToolChatClient):
            return "the client cannot call tools"
        if not self._tools.get(assessment.hazard_type.value):
            return f"no tools for {assessment.hazard_type.value}"
        if not cells and bbox is None:
            return "no cell centroids and no box"
        return None

    async def _with_tools(
        self,
        assessment: AggregateAssessment,
        given: Sequence[Evidence],
        cells: Sequence[Cell],
        at: datetime,
        bbox: BBox | None,
        missing: Sequence[MissingReading] = (),
    ) -> AnalystRun | tuple[str, tuple[Evidence, ...], int, int]:
        """The tool path: an :class:`AnalystRun`, or why it failed and what it read."""
        assert isinstance(self._client, ToolChatClient)
        hazard = assessment.hazard_type
        top = list(cells[: self._max_cells])
        messages: list[ChatMessage] = [
            ChatMessage(
                role="system",
                content=_load_system_prompt(hazard) + "\n\n" + read_prompt(TOOLS_PROMPT),
            ),
            ChatMessage(
                role="user", content=tool_message(assessment, given, top, at, bbox, missing)
            ),
        ]
        async with AsyncExitStack() as stack:
            opened = await stack.enter_async_context(self._clients())
            box = EvidenceToolbox(
                opened,
                at,
                tuple(self._tools[hazard.value]),
                tuple(cells),
                self._max_distance_km,
            )
            try:
                result = await run_tool_loop(
                    self._client,
                    messages,
                    box.tools(),
                    limits=self._limits,
                    max_tokens=self._max_tokens,
                    response_format="json_object",
                )
            except ToolLoopError as exc:
                errors = sum(e.error is not None for e in exc.executions)
                return f"tool loop: {exc.reason}", tuple(box.read), len(exc.executions), errors
        read = tuple(box.read)
        calls = len(result.executions)
        errors = sum(e.error is not None for e in result.executions)
        try:
            analysis = RiskAnalysis.model_validate_json(result.text)
        except (ValidationError, json.JSONDecodeError) as exc:
            return f"invalid JSON after the tools: {str(exc)[:200]}", read, calls, errors
        used = (*given, *read)
        log.info(
            "risk_analyst.tools_done",
            rounds=result.rounds,
            calls=calls,
            errors=errors,
            readings=[e.reading for e in read],
        )
        return AnalystRun(
            analysis,
            "tools",
            used,
            calls,
            errors,
            None,
            tuple(ungrounded_numbers(analysis, assessment, used, missing)),
            tuple(missing),
        )

    async def _with_evidence(
        self,
        assessment: AggregateAssessment,
        evidence: Sequence[Evidence] = (),
        missing: Sequence[MissingReading] = (),
    ) -> RiskAnalysis:
        """The path of 0.5.0: the summary and the evidence given, one repair, a fallback."""
        hazard = assessment.hazard_type
        user_msg = analyst_message(assessment, evidence, missing)
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=_load_system_prompt(hazard)),
            ChatMessage(role="user", content=user_msg),
        ]

        raw_first: str | None = None
        try:
            raw_first = await self._client.chat(messages, response_format="json_object")
            return RiskAnalysis.model_validate_json(raw_first)
        except (ValidationError, json.JSONDecodeError) as exc:
            log.warning("risk_analyst.repair_retry", error=str(exc))
        except Exception as exc:  # network etc. — never block the workflow
            return _neutral_fallback(f"chat client error: {type(exc).__name__}: {exc}", hazard)

        # One repair retry: feed the bad output + the error back to the model.
        repair_msg = ChatMessage(
            role="user",
            content=(
                "Risposta precedente non valida rispetto allo schema. "
                "Rispondi di nuovo con SOLO un oggetto JSON valido."
            ),
        )
        retry_messages = [
            *messages,
            ChatMessage(role="assistant", content=raw_first or ""),
            repair_msg,
        ]
        try:
            raw_retry = await self._client.chat(retry_messages, response_format="json_object")
            return RiskAnalysis.model_validate_json(raw_retry)
        except (ValidationError, json.JSONDecodeError) as exc:
            return _neutral_fallback(f"validation failed after retry: {exc}", hazard)
        except Exception as exc:
            return _neutral_fallback(f"chat client error during retry: {exc}", hazard)


__all__ = [
    "TOOLS_PROMPT",
    "AnalystRun",
    "EvidenceSource",
    "RiskAnalysis",
    "RiskAnalystAgent",
    "analyst_message",
    "tool_message",
    "ungrounded_numbers",
]
