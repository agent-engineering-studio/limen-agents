"""Briefing ChatAgent — Italian narrative bounded to MIN_WORDS-MAX_WORDS words.

Behaviour:

1. Render the assessment (plus the RiskAnalyst output when present)
   into a compact user message.
2. Call the LLM; count words; if length is inside ``[MIN_WORDS, MAX_WORDS]``
   → return.
3. If too short → one regeneration with explicit "extend, do not
   invent numbers" instruction.
4. If too long → soft-trim to the first MAX_WORDS words (preserves the
   opening narrative).
5. On terminal failure → fall back to a deterministic, schema-bound
   neutral briefing built from the breakdown.

The numbers of the story are checked, never changed: the rain figures
against the rain event the model received
(:func:`limen_core.rain_grounding.check_rain_text`), and for landslides the
IFFI figures against the reliability of the inventory in the region
(:mod:`limen_core.idrogeo_grounding`). A number not found ends up in a
warning; a person decides.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping
from functools import cache

import structlog
from limen_core.idrogeo_grounding import misattributed_numbers, unsupported_numbers
from limen_core.iffi import IffiReliability, iffi_reliability
from limen_core.models.context import AggregateAssessment, CellRiskRecord
from limen_core.models.hazard import DEFAULT_HAZARD, HazardType
from limen_core.models.risk import ComponentBreakdown, FloodBreakdown, WildfireBreakdown
from limen_core.rain_grounding import check_rain_text

from limen_agents.chat.registry import prompt_file, read_prompt
from limen_agents.chat.risk_analyst import RiskAnalysis
from limen_agents.grounding.format import format_citations, without_citations
from limen_agents.grounding.schema import GroundingQuery, GroundingResult
from limen_agents.grounding.service import GroundingService
from limen_agents.llm.base import ChatClient, ChatMessage

log = structlog.get_logger(__name__)


# A story that explains the concepts, not a list of numbers: still readable
# in two minutes.
MIN_WORDS = 220
MAX_WORDS = 400
# Regex captures word-like runs including hyphenated forms (e.g. "post-incendio").
_WORD_RE = re.compile(r"[\w\-']+", re.UNICODE)

#: The ISTAT code of each Italian region, by the id of its regional AOI
#: (``it-<name>``, as in Limen's national seed).
ITALIAN_REGION_CODES: Mapping[str, int] = {
    "it-piemonte": 1,
    "it-valle-d-aosta": 2,
    "it-lombardia": 3,
    "it-trentino-alto-adige": 4,
    "it-veneto": 5,
    "it-friuli-venezia-giulia": 6,
    "it-liguria": 7,
    "it-emilia-romagna": 8,
    "it-toscana": 9,
    "it-umbria": 10,
    "it-marche": 11,
    "it-lazio": 12,
    "it-abruzzo": 13,
    "it-molise": 14,
    "it-campania": 15,
    "it-puglia": 16,
    "it-basilicata": 17,
    "it-calabria": 18,
    "it-sicilia": 19,
    "it-sardegna": 20,
}

#: Gives the ISTAT region code of an AOI id, or ``None`` when it is not a region.
RegionCode = Callable[[str], int | None]


def region_code(aoi_id: str) -> int | None:
    """The ISTAT code of the region of the AOI; ``None`` if it is not a region."""
    return ITALIAN_REGION_CODES.get(aoi_id)


@cache
def _load_system_prompt(hazard: HazardType = DEFAULT_HAZARD) -> str:
    """The prompt of the hazard: a landslide persona narrating a fire is
    worse than silence."""
    name = prompt_file("briefing", hazard) or prompt_file("briefing", DEFAULT_HAZARD)
    assert name is not None
    return read_prompt(name)


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def trim_to_max(text: str, max_words: int = MAX_WORDS) -> str:
    """Keep the first ``max_words`` words, ending at the previous sentence boundary."""
    words = _WORD_RE.findall(text)
    if len(words) <= max_words:
        return text
    truncated = " ".join(words[:max_words])
    # Snap back to the end of the last sentence punctuation if possible.
    for punct in (". ", "? ", "! "):
        idx = truncated.rfind(punct)
        if idx != -1 and idx > len(truncated) * 0.5:
            return truncated[: idx + 1]
    return truncated + "."


def deterministic_briefing(
    *,
    aoi_id: str,
    n_cells: int,
    cells_by_level: Mapping[str, int],
    dominant_level: str,
    hazard: HazardType = DEFAULT_HAZARD,
    language: str = "it",
) -> str:
    """The briefing made from the numbers alone, without a model, in Italian or English.

    A **pure** function: no log, no network, same arguments ⇒ same text. It
    has two callers: the degradation of :class:`BriefingAgent` when the
    narrative model does not answer, and the APIs that read a row written by
    the hourly sweep before its story is enriched.

    The body is **per hazard**: a summary that talks of rainfall thresholds
    and historical landslides next to a wildfire score would be worse than
    silence.

    The closing says "without the narrative model" and not "for lack of a
    valid answer": waiting is now the normal case, not the failure.
    """
    counts = ", ".join(f"{k}: {v}" for k, v in sorted(cells_by_level.items()))
    if language == "en":
        return _deterministic_en(aoi_id, n_cells, counts, dominant_level, hazard)
    head = (
        f"La valutazione automatica del modello deterministico Limen indica per l'area "
        f"{aoi_id} una classe dominante {dominant_level}. "
        f"Le celle valutate sono {n_cells}; "
        f"la distribuzione per classe è {{{counts}}}. "
    )
    tail = (
        "La diagnosi numerica resta autorevole; il presente testo è un riassunto "
        "deterministico, prodotto senza il modello narrativo."
    )
    if hazard is HazardType.FLOOD:
        body = (
            "Per gli allagamenti il punteggio guarda avanti: combina la suscettibilità "
            "idraulica del luogo con il più forte fra la pioggia prevista nelle prossime "
            "72 ore e la portata prevista dei fiumi rispetto alla loro piena ordinaria. "
            "Un luogo in alto non si allaga anche se piove a valle, e un fiume di cui non "
            "si conosce la portata non conta come un fiume basso. La valutazione si "
            "aggiorna a ogni ciclo orario con le nuove previsioni; l'allerta che vale è "
            "quella del bollettino della Protezione Civile. "
        )
        return trim_to_max(head + body + tail, MAX_WORDS)
    if hazard is HazardType.WILDFIRE:
        body = (
            "Per l'incendio il punteggio è il pericolo meteorologico potenziale: quanto si "
            "propagherebbe un fuoco se partisse, non la probabilità che parta. Nasce "
            "dall'indice FWI, che misura quanto sono secchi i combustibili dopo i giorni "
            "di caldo, vento e pioggia, ed è modulato dal tipo di vegetazione e dalla "
            "pendenza. La valutazione si aggiorna a ogni ciclo orario con il meteo del "
            "giorno. "
        )
        return trim_to_max(head + body + tail, MAX_WORDS)
    base = (
        head + "Il contributo statico riflette suscettibilità storica, densità IFFI, "
        "pendenza, classe PAI e indice litologico; il contributo meteorico "
        "riflette l'eccesso sulla soglia Caine, l'indice di precipitazione "
        "antecedente e l'umidità del suolo. La componente sismica considera "
        "gli eventi con magnitudo significativa nelle ultime giornate; "
        "la componente post-incendio è attiva solo entro la finestra di amplificazione. "
        "Le aree più esposte coincidono con i settori a maggiore densità di "
        "frane storiche e pendenze rilevanti; nei prossimi cicli la diagnosi "
        "verrà rivalutata con cadenza oraria appoggiandosi alle nuove osservazioni "
        "meteorologiche e sismologiche disponibili. " + tail
    )
    return trim_to_max(base, MAX_WORDS)


def _deterministic_en(
    aoi_id: str, n_cells: int, counts: str, dominant_level: str, hazard: HazardType
) -> str:
    """The same deterministic summary, in English, sentence by sentence."""
    head = (
        f"The automatic assessment of Limen's deterministic model gives the area "
        f"{aoi_id} a dominant class of {dominant_level}. "
        f"{n_cells} cells were assessed; "
        f"the distribution by class is {{{counts}}}. "
    )
    tail = (
        "The numerical diagnosis remains authoritative; this text is a deterministic "
        "summary, produced without the narrative model."
    )
    if hazard is HazardType.FLOOD:
        body = (
            "For floods the score looks ahead: it combines the hydraulic susceptibility "
            "of the place with the stronger of the rain forecast over the next 72 hours "
            "and the forecast river discharge compared with each river's ordinary high "
            "flow. A place on high ground does not flood even if it rains downstream, and "
            "a river whose discharge is unknown does not count as a low river. The "
            "assessment is updated at every hourly cycle with the new forecasts; the "
            "warning that applies is the one in the Civil Protection bulletin. "
        )
    elif hazard is HazardType.WILDFIRE:
        body = (
            "For wildfire the score is the potential weather-driven danger: how far a "
            "fire would spread if it started, not the probability that it starts. It "
            "comes from the FWI index, which measures how dry the fuels are after the "
            "days of heat, wind and rain, and is modulated by vegetation type and slope. "
            "The assessment is updated at every hourly cycle with the day's weather. "
        )
    else:
        body = (
            "The static contribution reflects historical susceptibility, IFFI density, "
            "slope, PAI class and lithological index; the weather contribution reflects "
            "the excess over the Caine threshold, the antecedent precipitation index and "
            "soil moisture. The seismic component considers events of significant "
            "magnitude in recent days; the post-fire component is active only within the "
            "amplification window. The most exposed areas coincide with the sectors with "
            "the highest density of historical landslides and significant slopes; in the "
            "next cycles the diagnosis will be reassessed hourly using the new weather "
            "and seismological observations available. "
        )
    return trim_to_max(head + body + tail, MAX_WORDS)


def _fallback_briefing(assessment: AggregateAssessment, *, reason: str) -> str:
    """:func:`fallback_briefing` plus the log of the degradation.

    Emits ``llm.fallback`` — the same event the RiskAnalyst uses — because the
    return value is indistinguishable from a successful briefing to every
    caller downstream. Without the log there is nothing to tell a healthy
    engine from a dead one.
    """
    log.warning("llm.fallback", role="Briefing", reason=reason)
    return fallback_briefing(assessment)


def fallback_briefing(assessment: AggregateAssessment) -> str:
    """The deterministic text of a region: the same as the fallback.

    Public because whoever stores the explanation must be able to tell
    whether the text in hand was written by the model or not — from outside
    the two are indistinguishable, and a page must not credit the model with
    a text of its own.
    """
    top = assessment.top_cells[0] if assessment.top_cells else None
    return deterministic_briefing(
        aoi_id=assessment.aoi_id,
        n_cells=assessment.n_cells,
        cells_by_level=assessment.cells_by_level,
        dominant_level=top.level.value if top else "None",
        hazard=assessment.hazard_type,
    )


def region_iffi_reliability(
    assessment: AggregateAssessment, region_code: RegionCode = region_code
) -> IffiReliability | None:
    """How far to trust IFFI in the region of the AOI; landslides only."""
    if assessment.hazard_type is not HazardType.LANDSLIDE:
        return None
    return iffi_reliability("regioni", region_code(assessment.aoi_id))


def iffi_reliability_note(
    assessment: AggregateAssessment, region_code: RegionCode = region_code
) -> str:
    """How far to trust IFFI in the region, for the landslide story.

    One line for the model, which reports it as a limit of the data: a low
    IFFI density is not proof of safety. Empty for the other hazards and for
    an AOI that is not a region. It does not touch the score.
    """
    a = region_iffi_reliability(assessment, region_code)
    if a is None:
        return ""
    return f"\nAffidabilità dell'inventario IFFI: {a.lettura}\n"


def with_idrogeo_source(text: str, reliability: IffiReliability | None, message: str) -> str:
    """The briefing with the IFFI citation among the sources, and its numbers checked.

    Only if the model received the reliability of the inventory. The citation
    is the ``source`` of ispra-idrogeo, not a generic one, and goes in the
    «Fonti» block (which the number checks strip). The numbers of the story
    are checked against the reliability and the message
    (:func:`limen_core.idrogeo_grounding.unsupported_numbers`), and against
    the figure they are said of
    (:func:`limen_core.idrogeo_grounding.misattributed_numbers`): one not
    found or misattributed ends up in a warning, the text does not change
    (a person decides, as for the reviewer).
    """
    if reliability is None:
        return text
    story = without_citations(text)
    not_found = unsupported_numbers(story, reliability.model_dump(), message)
    if not_found:
        log.warning("briefing.idrogeo.numeri_non_trovati", numeri=not_found[:10])
    swapped = misattributed_numbers(story, reliability.model_dump())
    if swapped:
        log.warning(
            "briefing.idrogeo.numeri_attribuiti_male",
            numeri=[{"detto": m.said, "di": m.key, "nei_fatti": m.fact} for m in swapped[:10]],
        )
    line = f"- {reliability.fonte}"
    if line in text:
        return text
    if story == text:
        return f"{text}\n\n**Fonti**\n{line}"
    return f"{text}\n{line}"


def _caine_note(cell: CellRiskRecord) -> str:
    """The mention of the Caine threshold, only where it exists.

    It is an intensity-duration threshold for landslide triggering: writing
    it next to a wildfire score would be noise, not context.
    """
    breakdown = cell.breakdown
    if not isinstance(breakdown, ComponentBreakdown):
        return ""
    exceeded = "sì" if breakdown.meteo_terms.caine_excess > 0 else "no"
    note = f" soglia_caine_superata={exceeded}"
    event = breakdown.meteo_terms.evento_pioggia
    if event is None:
        return note
    return (
        f"{note} pioggia_evento_mm={event.cumulata_mm:.0f} durata_evento_h={event.durata_h:.0f} "
        f"intensita_evento_mm_h={event.intensita_mm_h:.1f} "
        f"intensita_di_soglia_mm_h={event.soglia_mm_h:.1f}"
    )


def rain_facts(assessment: AggregateAssessment) -> list[dict[str, float]]:
    """The rain events the message gives the model, with the units in the names.

    They are the facts the story is read against: every number with «mm»,
    «mm/h» or «ore» must be one of these, rounded as in the message.
    """
    facts = []
    for c in assessment.top_cells[:5]:
        b = c.breakdown
        if isinstance(b, ComponentBreakdown) and b.meteo_terms.evento_pioggia is not None:
            e = b.meteo_terms.evento_pioggia
            facts.append(
                {
                    "cumulated_mm": round(e.cumulata_mm),
                    "duration_h": round(e.durata_h),
                    "intensity_mm_h": round(e.intensita_mm_h, 1),
                    "threshold_intensity_mm_h": round(e.soglia_mm_h, 1),
                }
            )
    return facts


def check_rain(text: str, facts: list[dict[str, float]], message: str) -> None:
    """A rain number of the story that the facts do not have ends up in a warning.

    As for IdroGEO the text does not change: a person decides.
    """
    if not facts:
        return
    try:
        wrong = check_rain_text(without_citations(text), facts, question=message)
    except ValueError as exc:
        # The library reads «10.10.26» as a number and cannot convert it: a
        # check that only warns must not stop the story.
        log.warning("briefing.pioggia.controllo_fallito", error=str(exc))
        return
    if wrong:
        log.warning("briefing.pioggia.numeri_non_trovati", numeri=[m.text for m in wrong[:10]])


def _hazard_notes(cell: CellRiskRecord) -> str:
    """The raw data that explain the number, per hazard.

    For floods the rain forecast over 72 hours and the river discharge ratio
    (``n.d.`` when the river is unknown, which does not mean low); for
    wildfire the FWI index and the drought code DC. They are the numbers the
    prompt asks the model to use: without them, it would paraphrase the score.
    """
    b = cell.breakdown
    if isinstance(b, ComponentBreakdown):
        return _caine_note(cell)
    if isinstance(b, FloodBreakdown):
        rain = "n.d." if b.rain_mm is None else f"{b.rain_mm:.0f}"
        river = "n.d." if b.discharge_ratio is None else f"{b.discharge_ratio:.2f}"
        return f" pioggia_prevista_72h_mm={rain} portata_su_piena_ordinaria={river}"
    if isinstance(b, WildfireBreakdown) and b.fire_weather is not None:
        return f" fwi={b.fire_weather.fwi:.1f} dc={b.fire_weather.dc:.0f}"
    return ""


class BriefingAgent:
    """Generates the Italian narrative briefing.

    When a :class:`GroundingService` is injected, the agent runs an advisory
    KG lookup *in parallel* with the LLM call. The grounding result is
    best-effort — a failure / timeout simply means the briefing ships without
    citations. Numeric scoring outputs are NEVER altered by this path.

    ``region_code`` maps an AOI id to the ISTAT code of its region, for the
    IFFI reliability of landslide stories; the default reads
    :data:`ITALIAN_REGION_CODES`. Pass ``lambda _: None`` to leave IFFI out.
    """

    role_name = "Briefing"

    def __init__(
        self,
        client: ChatClient,
        *,
        grounding: GroundingService | None = None,
        region_code: RegionCode = region_code,
    ) -> None:
        self._client = client
        self._grounding = grounding
        self._region_code = region_code

    def user_message(
        self,
        assessment: AggregateAssessment,
        analysis: RiskAnalysis | None,
    ) -> str:
        top_lines = []
        for c in assessment.top_cells[:5]:
            # Top-3 component drivers + Caine exceedance: anchors the
            # narrative to the quantitative breakdown so the LLM cites real
            # drivers instead of paraphrasing the score.
            drivers = sorted(c.breakdown.components().items(), key=lambda kv: kv[1], reverse=True)[
                :3
            ]
            drivers_txt = ", ".join(f"{name}={value:.2f}" for name, value in drivers)
            top_lines.append(
                f"- {c.cell_id} score={c.score:.3f} level={c.level.value} "
                f"driver=[{drivers_txt}]{_hazard_notes(c)}"
            )
        analysis_part = ""
        if analysis is not None:
            analysis_part = (
                "\nAnalisi RiskAnalyst:\n"
                f"- driver: {analysis.driver}\n"
                f"- anomalies: {', '.join(analysis.anomalies) or '(nessuna)'}\n"
                f"- attention_window_hours: {analysis.attention_window_hours}\n"
                f"- confidence: {analysis.confidence:.2f}\n"
            )
        return (
            f"Aoi: {assessment.aoi_id}\n"
            f"Pericolo: {assessment.hazard_type.value}\n"
            f"Model: {assessment.model_version}\n"
            f"Celle: {assessment.n_cells}; "
            f"high+: {assessment.cells_high_or_above}; "
            f"distribuzione: {assessment.cells_by_level}\n"
            f"Top cells:\n"
            + "\n".join(top_lines)
            + analysis_part
            + iffi_reliability_note(assessment, self._region_code)
        )

    async def brief(
        self,
        assessment: AggregateAssessment,
        analysis: RiskAnalysis | None = None,
    ) -> str:
        message = self.user_message(assessment, analysis)
        messages: list[ChatMessage] = [
            ChatMessage(role="system", content=_load_system_prompt(assessment.hazard_type)),
            ChatMessage(role="user", content=message),
        ]
        reliability = region_iffi_reliability(assessment, self._region_code)
        rain = rain_facts(assessment)

        async def final(text: str) -> str:
            check_rain(text, rain, message)
            with_citations = await self._append_citations(text, grounding_task)
            return with_idrogeo_source(with_citations, reliability, message)

        # Kick off the advisory KG lookup CONCURRENTLY so its latency
        # overlaps with the LLM call — it can never extend total budget
        # beyond max(LLM, kg timeout). Failures here are swallowed
        # downstream when we render citations.
        grounding_task: asyncio.Task[GroundingResult] | None = None
        if self._grounding is not None and analysis is not None:
            grounding_task = asyncio.create_task(
                self._run_grounding(assessment=assessment, analysis=analysis),
                name="briefing-grounding",
            )

        try:
            text = await self._client.chat(messages)
        except Exception as exc:
            log.warning(
                "briefing.chat_error",
                error=str(exc),
                error_type=type(exc).__name__,
            )
            if grounding_task is not None:
                grounding_task.cancel()
            return _fallback_briefing(assessment, reason=f"chat error: {type(exc).__name__}")

        words = count_words(text)
        log.info("briefing.length", words=words)

        if MIN_WORDS <= words <= MAX_WORDS:
            return await final(text)
        if words > MAX_WORDS:
            return await final(trim_to_max(text, MAX_WORDS))

        # Too short → one regeneration with explicit instruction.
        log.info("briefing.regenerate", reason="too_short", words=words)
        extend_msg = ChatMessage(
            role="user",
            content=(
                f"Il briefing precedente era di {words} parole. "
                "Espandi il contenuto fino a stare nell'intervallo "
                f"{MIN_WORDS}-{MAX_WORDS} parole, "
                "**senza introdurre nuovi numeri** non presenti nei dati. "
                "Mantieni stile e regole."
            ),
        )
        try:
            retry = await self._client.chat(
                [*messages, ChatMessage(role="assistant", content=text), extend_msg]
            )
        except Exception as exc:
            log.warning("briefing.retry_error", error=str(exc))
            if grounding_task is not None:
                grounding_task.cancel()
            return _fallback_briefing(
                assessment, reason=f"chat error on length retry: {type(exc).__name__}"
            )

        retry_words = count_words(retry)
        log.info("briefing.length.retry", words=retry_words)
        if MIN_WORDS <= retry_words <= MAX_WORDS:
            return await final(retry)
        if retry_words > MAX_WORDS:
            return await final(trim_to_max(retry, MAX_WORDS))
        if grounding_task is not None:
            grounding_task.cancel()
        return _fallback_briefing(
            assessment, reason=f"still out of range after retry ({retry_words} words)"
        )

    # ------------------------------------------------------------------
    # KG grounding — advisory, never authoritative.
    # ------------------------------------------------------------------
    async def _run_grounding(
        self,
        *,
        assessment: AggregateAssessment,
        analysis: RiskAnalysis,
    ) -> GroundingResult:
        """Best-effort KG query. Returns empty result on any failure."""
        if self._grounding is None:
            return GroundingResult(
                query=GroundingQuery(region=assessment.aoi_id, mechanism=analysis.driver),  # type: ignore[arg-type]
                passages=(),
            )
        query = GroundingQuery(
            region=assessment.aoi_id,
            mechanism=analysis.driver,  # type: ignore[arg-type]
            top_k=self._grounding.top_k,
        )
        try:
            return await self._grounding.ground(query)
        except Exception as exc:
            log.warning(
                "briefing.grounding_error",
                error=str(exc),
                error_type=type(exc).__name__,
            )
            return GroundingResult(query=query, passages=())

    async def _append_citations(
        self,
        narrative: str,
        grounding_task: asyncio.Task[GroundingResult] | None,
    ) -> str:
        """Wait briefly for the KG task, then splice citations in.

        The await is bounded: the task's own internal timeout (set by
        :class:`GroundingService`) already caps the wait. We accept the
        result here even if it's empty — that's the "no citations"
        branch.
        """
        if grounding_task is None:
            return narrative
        try:
            result = await grounding_task
        except asyncio.CancelledError:
            return narrative
        except Exception as exc:
            log.warning(
                "briefing.grounding_task_error",
                error=str(exc),
                error_type=type(exc).__name__,
            )
            return narrative
        block = format_citations(result)
        if not block:
            log.info("briefing.grounding.no_citations")
            return narrative
        log.info("briefing.grounding.cited", passages=len(result.passages))
        return f"{narrative}\n\n{block}"


__all__ = [
    "ITALIAN_REGION_CODES",
    "MAX_WORDS",
    "MIN_WORDS",
    "BriefingAgent",
    "RegionCode",
    "check_rain",
    "count_words",
    "deterministic_briefing",
    "fallback_briefing",
    "iffi_reliability_note",
    "rain_facts",
    "region_code",
    "region_iffi_reliability",
    "trim_to_max",
    "with_idrogeo_source",
]
