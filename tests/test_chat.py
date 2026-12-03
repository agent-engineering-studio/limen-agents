"""The chat agents: analyst, briefing, translator, data-quality paragraph. No network."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
import structlog
from limen_core.evidence import Evidence, Gathered, MissingReading
from limen_core.idrogeo_grounding import misattributed_numbers
from limen_core.models.context import AggregateAssessment, CellRiskRecord
from limen_core.models.hazard import HazardType
from limen_core.models.risk import (
    ComponentBreakdown,
    EventoPioggia,
    FireWeatherState,
    FloodBreakdown,
    MeteoBreakdown,
    RiskLevel,
    StaticBreakdown,
    WildfireBreakdown,
)

from limen_agents.chat import (
    PROMPT_PACKAGE,
    BriefingAgent,
    RiskAnalysis,
    RiskAnalystAgent,
    StoryTranslator,
    briefing,
    has_narrative,
    prompt_file,
    rephrase_data_quality,
)
from limen_agents.chat.briefing import (
    ITALIAN_REGION_CODES,
    MAX_WORDS,
    MIN_WORDS,
    _fallback_briefing,
    _hazard_notes,
    check_rain,
    count_words,
    deterministic_briefing,
    fallback_briefing,
    iffi_reliability_note,
    rain_facts,
    region_code,
    region_iffi_reliability,
    trim_to_max,
    with_idrogeo_source,
)
from limen_agents.chat.briefing import _load_system_prompt as briefing_prompt
from limen_agents.chat.event_extractor import REGIONS
from limen_agents.chat.risk_analyst import _load_system_prompt as analyst_prompt
from limen_agents.chat.risk_analyst import _neutral_fallback, analyst_message, ungrounded_numbers
from limen_agents.chat.translator import numbers, numbers_within, same_numbers
from limen_agents.grounding import GroundingQuery, GroundingResult, GroundingService, Passage
from limen_agents.llm import ChatMessage, StubChatClient

T = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
NO_IFFI = {"region_code": lambda _aoi: None}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
def _landslide(
    cell_id: str,
    *,
    score: float,
    level: RiskLevel,
    s: float = 0.0,
    m: float = 0.0,
    e: float = 0.0,
    static_terms: StaticBreakdown | None = None,
    meteo_terms: MeteoBreakdown | None = None,
) -> CellRiskRecord:
    return CellRiskRecord(
        cell_id=cell_id,
        hazard_type=HazardType.LANDSLIDE,
        score=score,
        level=level,
        breakdown=ComponentBreakdown(
            s=s,
            m=m,
            e=e,
            f=0.0,
            h=0.0,
            k=0.0,
            static_terms=static_terms
            or StaticBreakdown(susc_ispra=0, iffi_density=0, slope=0, pai=0, litho_weight=0),
            meteo_terms=meteo_terms
            or MeteoBreakdown(caine_excess=0, caine_norm=0, api_factor=0.5, soil_factor=0.5),
        ),
    )


def _assessment(aoi_id: str = "aoi-test", **kw: Any) -> AggregateAssessment:
    top_cell = _landslide(
        f"{aoi_id}|0|0",
        score=0.55,
        level=RiskLevel.High,
        s=0.48,
        m=0.42,
        e=0.05,
        static_terms=StaticBreakdown(
            susc_ispra=0.4, iffi_density=0.5, slope=0.6, pai=0.4, litho_weight=0.5
        ),
        meteo_terms=kw.pop(
            "meteo_terms",
            MeteoBreakdown(caine_excess=0.1, caine_norm=0.1, api_factor=0.6, soil_factor=0.5),
        ),
    )
    base: dict[str, Any] = {
        "aoi_id": aoi_id,
        "model_version": "limen-deterministic-v1",
        "valuation_time": T,
        "n_cells": 1,
        "cells_high_or_above": 1,
        "cells_by_level": {"High": 1},
        "top_cells": [top_cell],
    }
    return AggregateAssessment.model_validate(base | kw)


def _flood() -> AggregateAssessment:
    cell = CellRiskRecord(
        cell_id="c1",
        hazard_type=HazardType.FLOOD,
        score=0.75,
        level=RiskLevel.VeryHigh,
        breakdown=FloodBreakdown(susceptibility=0.8, pluvial=0.94, fluvial=0.0, rain_mm=111.7),
    )
    return AggregateAssessment(
        aoi_id="it-friuli-venezia-giulia",
        hazard_type=HazardType.FLOOD,
        model_version="flood-v1",
        valuation_time=datetime(2026, 10, 6, 7, 0, tzinfo=UTC),
        n_cells=1,
        cells_high_or_above=1,
        cells_by_level={"VeryHigh": 1},
        top_cells=[cell],
    )


def _empty(aoi_id: str, hazard: HazardType) -> AggregateAssessment:
    return AggregateAssessment(
        aoi_id=aoi_id,
        hazard_type=hazard,
        model_version="v1",
        valuation_time=datetime(2026, 11, 23, tzinfo=UTC),
        n_cells=1,
        cells_high_or_above=0,
        cells_by_level={"Low": 1},
        top_cells=[],
    )


def _words(n: int, word: str = "parola") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


class _Recorder:
    """A client that records the messages and always answers the same."""

    def __init__(self, answer: str | Exception, *, delay: float = 0.0) -> None:
        self.answer = answer
        self.delay = delay
        self.messages: list[Sequence[ChatMessage]] = []

    @property
    def model(self) -> str:
        return "recorder"

    async def chat(self, messages: Sequence[ChatMessage], **_: Any) -> str:
        self.messages.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


_VALID_ANALYSIS = json.dumps(
    {
        "driver": "meteo_trigger",
        "anomalies": ["test anomaly"],
        "attention_window_hours": 48,
        "confidence": 0.5,
    }
)


# ---------------------------------------------------------------------------
# Prompts and packaging
# ---------------------------------------------------------------------------
def test_the_prompts_ship_with_the_package() -> None:
    names = {p.name for p in resources.files(PROMPT_PACKAGE).iterdir() if p.name.endswith(".md")}
    assert names == {
        "briefing.it.md",
        "briefing.flood.it.md",
        "briefing.wildfire.it.md",
        "risk_analyst.it.md",
        "risk_analyst.flood.it.md",
        "risk_analyst.wildfire.it.md",
        "risk_analyst.strumenti.it.md",
        "conferma_eventi.it.md",
        "estrattore_eventi.it.md",
        "fedelta.it.md",
        "qualita_dati.it.md",
        "traduzione.en.md",
    }


def test_each_hazard_has_its_prompt() -> None:
    assert prompt_file("briefing", HazardType.LANDSLIDE) == "briefing.it.md"
    assert prompt_file("briefing", HazardType.FLOOD) == "briefing.flood.it.md"
    assert prompt_file("nobody", HazardType.FLOOD) is None
    assert all(has_narrative(h) for h in HazardType)
    assert "alluvione" in briefing_prompt(HazardType.FLOOD)
    assert "72 ore" in briefing_prompt(HazardType.FLOOD)
    assert "potenziale" in briefing_prompt(HazardType.WILDFIRE)
    assert "frane" in briefing_prompt(HazardType.LANDSLIDE)
    assert "pluvial_rain" in analyst_prompt(HazardType.FLOOD)
    assert "fire_weather" in analyst_prompt(HazardType.WILDFIRE)


def test_the_agents_import_neither_the_app_nor_the_libraries() -> None:
    """limen-agents reaches the open-data libraries only through limen-core."""
    assert "limen" not in sys.modules
    src = Path(__file__).parents[1] / "src" / "limen_agents"
    for path in [*src.joinpath("chat").glob("*.py"), *src.joinpath("grounding").glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        for banned in ("ispra_idrogeo", "rainfall_thresholds", "from limen.", "import limen\n"):
            assert banned not in text, (path.name, banned)


# ---------------------------------------------------------------------------
# RiskAnalystAgent
# ---------------------------------------------------------------------------
async def test_risk_analyst_returns_valid_schema() -> None:
    client = StubChatClient(default=_VALID_ANALYSIS)
    out = await RiskAnalystAgent(client).analyse(_assessment())
    assert isinstance(out, RiskAnalysis)
    assert out.driver == "meteo_trigger"
    (call,) = client.calls
    assert call[0].content == analyst_prompt(HazardType.LANDSLIDE)
    assert call[1].content.startswith("AOI: aoi-test\nHazard: landslide\n")


async def test_risk_analyst_repairs_invalid_json_then_succeeds() -> None:
    client = StubChatClient(canned_responses=["this is not JSON", _VALID_ANALYSIS])
    out = await RiskAnalystAgent(client).analyse(_assessment())
    assert out.driver == "meteo_trigger"
    assert out.attention_window_hours == 48
    assert len(client.calls) == 2  # original + repair retry
    assert client.calls[1][-2].content == "this is not JSON"


async def test_risk_analyst_falls_back_after_two_failures() -> None:
    client = StubChatClient(canned_responses=["nope", "{ still invalid"])
    with structlog.testing.capture_logs() as logs:
        out = await RiskAnalystAgent(client).analyse(_assessment())
    assert out.driver == "static_susceptibility"  # neutral fallback
    assert out.confidence == pytest.approx(0.30)
    assert any("fallback" in a.lower() for a in out.anomalies)
    assert [e["event"] for e in logs] == ["risk_analyst.repair_retry", "llm.fallback"]
    assert logs[1]["role"] == "RiskAnalyst" and logs[1]["log_level"] == "warning"


@pytest.mark.parametrize("fail_on", [1, 2])
async def test_risk_analyst_falls_back_on_client_exception(fail_on: int) -> None:
    class _Boom(StubChatClient):
        async def chat(self, messages: Sequence[ChatMessage], **_: Any) -> str:  # type: ignore[override]
            self.calls.append(tuple(messages))
            if len(self.calls) >= fail_on:
                raise RuntimeError("simulated network failure")
            return "bad json"

    out = await RiskAnalystAgent(_Boom()).analyse(_assessment())
    assert isinstance(out, RiskAnalysis)
    assert any("fallback" in a.lower() for a in out.anomalies)


async def test_the_analyst_accepts_the_flood_causes() -> None:
    answer = '{"driver": "pluvial_rain", "anomalies": [], "attention_window_hours": 72, "confidence": 0.6}'
    client = _Recorder(answer)
    analysis = await RiskAnalystAgent(client).analyse(_flood())
    assert analysis.driver == "pluvial_rain"
    assert "pluvial_rain" in client.messages[0][0].content


def test_the_fallback_has_the_cause_of_its_hazard() -> None:
    assert _neutral_fallback("x", HazardType.FLOOD).driver == "hydraulic_susceptibility"
    assert _neutral_fallback("x", HazardType.WILDFIRE).driver == "fuel_load"
    assert _neutral_fallback("x").driver == "static_susceptibility"


def test_numbers_in_anomalies_must_come_from_the_summary_or_the_evidence() -> None:
    assessment = _assessment()
    analysis = RiskAnalysis(
        driver="meteo_trigger",
        anomalies=["pioggia radar 48.6 mm (dpc_radar)", "frane censite 17 entro 1 km"],
        attention_window_hours=24,
        confidence=0.6,
    )
    ev = Evidence("dpc_radar", "radar_rain", {"hours": 24}, {"mm": 48.6})
    assert ungrounded_numbers(analysis, assessment, [ev]) == ["17"]
    assert sorted(ungrounded_numbers(analysis, assessment)) == ["17", "48.6"]


async def test_the_evidence_reaches_the_analyst() -> None:
    ev = Evidence("dpc_radar", "radar_rain", {"hours": 24}, {"mm": 31.4, "hours": 24})
    client = StubChatClient(default=_VALID_ANALYSIS)
    await RiskAnalystAgent(client).analyse(_assessment(), [ev])
    message = client.calls[0][-1].content
    assert message == analyst_message(_assessment(), [ev])
    assert "<evidence>" in message
    assert '{"mm":31.4,"hours":24}' in message
    assert analyst_message(_assessment()) == analyst_message(_assessment(), [])
    assert "<evidence>" not in analyst_message(_assessment())


async def test_the_readings_not_read_reach_the_analyst() -> None:
    # A Gathered (limen-core gather_report) carries the readings that failed:
    # the model reads them as not read, not as an empty answer.
    ev = Evidence("dpc_radar", "radar_rain", {"hours": 24}, {"mm": 31.4})
    miss = MissingReading("river_discharge", "glofas_ewds", "a", "timeout")
    found = Gathered(evidence=[ev], missing=[miss])
    client = StubChatClient(default=_VALID_ANALYSIS)
    await RiskAnalystAgent(client).analyse(_assessment(), found)
    message = client.calls[0][-1].content
    assert message == analyst_message(_assessment(), [ev], [miss])
    assert "glofas_ewds.river_discharge(cell a): NOT READ" in message
    assert '{"mm":31.4}' in message


async def test_a_callable_may_give_a_gathered() -> None:
    ev = Evidence("dpc_radar", "radar_rain", {"hours": 24}, {"mm": 31.4})
    miss = MissingReading("model_rain", "icon2i", None, "failed", "HTTP 503")

    async def read() -> Gathered:
        return Gathered(evidence=[ev], missing=[miss])

    client = StubChatClient(default=_VALID_ANALYSIS)
    run = await RiskAnalystAgent(client).analyse_traced(_assessment(), read)
    assert run.evidence == (ev,)
    assert run.missing == (miss,)
    assert "icon2i.model_rain(area): NOT READ" in client.calls[0][-1].content


def test_a_list_is_read_as_before() -> None:
    ev = Evidence("dpc_radar", "radar_rain", {"hours": 24}, {"mm": 31.4})
    assert analyst_message(_assessment(), [ev]) == analyst_message(_assessment(), [ev], [])


# ---------------------------------------------------------------------------
# BriefingAgent
# ---------------------------------------------------------------------------
async def test_briefing_in_range_is_returned() -> None:
    text = _words(250)
    client = StubChatClient(default=text)
    with structlog.testing.capture_logs() as logs:
        out = await BriefingAgent(client).brief(_assessment())
    assert out == text
    assert MIN_WORDS <= count_words(out) <= MAX_WORDS
    assert logs == [{"event": "briefing.length", "words": 250, "log_level": "info"}]


async def test_briefing_trims_overlong_response() -> None:
    client = StubChatClient(canned_responses=[" ".join(["parola"] * (MAX_WORDS + 50))])
    text = await BriefingAgent(client).brief(_assessment())
    assert count_words(text) <= MAX_WORDS


async def test_briefing_regenerates_when_too_short() -> None:
    client = StubChatClient(canned_responses=["Solo poche parole.", " ".join(["alfa"] * 300)])
    text = await BriefingAgent(client).brief(_assessment())
    assert count_words(text) >= MIN_WORDS
    assert len(client.calls) == 2  # original + regenerate
    assert "Il briefing precedente era di 3 parole." in client.calls[1][-1].content


async def test_an_overlong_retry_is_trimmed() -> None:
    client = StubChatClient(canned_responses=["corto", " ".join(["beta"] * (MAX_WORDS + 9))])
    assert count_words(await BriefingAgent(client).brief(_assessment())) == MAX_WORDS


async def test_briefing_falls_back_when_retry_also_fails() -> None:
    client = StubChatClient(canned_responses=["troppo corto", "anche questo"])
    with structlog.testing.capture_logs() as logs:
        text = await BriefingAgent(client).brief(_assessment())
    assert text == fallback_briefing(_assessment())
    assert "aoi-test" in text
    fallback = next(e for e in logs if e["event"] == "llm.fallback")
    assert fallback["role"] == "Briefing"
    assert fallback["reason"] == "still out of range after retry (2 words)"


async def test_briefing_falls_back_on_chat_errors() -> None:
    class _SecondFails(StubChatClient):
        async def chat(self, messages: Sequence[ChatMessage], **_: Any) -> str:  # type: ignore[override]
            self.calls.append(tuple(messages))
            if len(self.calls) == 2:
                raise RuntimeError("down")
            return "corto"

    with structlog.testing.capture_logs() as logs:
        first = await BriefingAgent(_Recorder(RuntimeError("down"))).brief(_assessment())
        second = await BriefingAgent(_SecondFails()).brief(_assessment())
    assert first == second == fallback_briefing(_assessment())
    events = [e["event"] for e in logs]
    assert events[:2] == ["briefing.chat_error", "llm.fallback"]
    assert "briefing.retry_error" in events


def test_word_counter_and_trim() -> None:
    assert count_words("uno due tre") == 3
    assert count_words("parole-composte sì") == 2
    trimmed = trim_to_max(_words(300), 100)
    assert count_words(trimmed) <= 100
    sentences = "Una frase lunga quanto basta. " * 30
    assert trim_to_max(sentences, 50).endswith("basta.")
    assert trim_to_max("breve", 10) == "breve"


def test_fallback_briefing_is_safe() -> None:
    text = _fallback_briefing(_assessment(), reason="test")
    assert count_words(text) <= MAX_WORDS
    assert "aoi-test" in text
    empty = fallback_briefing(_empty("it-x", HazardType.FLOOD))
    assert "classe dominante None" in empty


def test_the_deterministic_text_speaks_of_the_right_hazard() -> None:
    common: dict[str, Any] = {
        "aoi_id": "it-x",
        "n_cells": 10,
        "cells_by_level": {"High": 2},
        "dominant_level": "High",
    }
    flood = deterministic_briefing(**common, hazard=HazardType.FLOOD)
    fire = deterministic_briefing(**common, hazard=HazardType.WILDFIRE)
    landslide = deterministic_briefing(**common)
    assert "72 ore" in flood and "Caine" not in flood
    assert "potenziale" in fire and "IFFI" not in fire
    assert "Caine" in landslide


def test_the_deterministic_text_has_its_english_version() -> None:
    common: dict[str, Any] = {
        "aoi_id": "it-puglia",
        "n_cells": 100,
        "cells_by_level": {"High": 3, "Low": 97},
        "dominant_level": "High",
    }
    for hazard in HazardType:
        en = deterministic_briefing(**common, hazard=hazard, language="en")
        it = deterministic_briefing(**common, hazard=hazard)
        assert en != it
        assert "without the narrative model" in en
        assert same_numbers(it, en)


def test_the_raw_data_reach_the_model_per_hazard() -> None:
    [cell] = _flood().top_cells
    assert "pioggia_prevista_72h_mm=112" in _hazard_notes(cell)
    # Unknown river: «n.d.», not a zero that would read "low river".
    assert "portata_su_piena_ordinaria=n.d." in _hazard_notes(cell)
    fire = CellRiskRecord(
        cell_id="c2",
        hazard_type=HazardType.WILDFIRE,
        score=0.69,
        level=RiskLevel.High,
        breakdown=WildfireBreakdown(
            fwi_norm=0.72,
            fuel=1.0,
            slope=0.0,
            fire_weather=FireWeatherState(
                day=date(2026, 10, 2), ffmc=91.0, dmc=92.0, dc=543.1, isi=10.5, bui=129.2, fwi=36.23
            ),
        ),
    )
    assert _hazard_notes(fire) == " fwi=36.2 dc=543"
    no_weather = fire.model_copy(
        update={"breakdown": fire.breakdown.model_copy(update={"fire_weather": None})}
    )
    assert _hazard_notes(no_weather) == ""
    assert _hazard_notes(_assessment().top_cells[0]) == " soglia_caine_superata=sì"


async def test_the_flood_briefing_uses_its_prompt() -> None:
    client = _Recorder("parola " * 230)
    await BriefingAgent(client).brief(_flood())
    system, user = client.messages[0][0].content, client.messages[0][1].content
    assert "alluvione" in system
    assert "Pericolo: flood" in user
    assert "pioggia_prevista_72h_mm=112" in user


async def test_the_analysis_reaches_the_briefing_message() -> None:
    analysis = RiskAnalysis(
        driver="meteo_trigger", anomalies=[], attention_window_hours=24, confidence=0.78
    )
    message = BriefingAgent(StubChatClient(), **NO_IFFI).user_message(_assessment(), analysis)
    assert "- anomalies: (nessuna)\n" in message
    assert "- confidence: 0.78\n" in message
    assert "driver=[S=0.48, M=0.42, E=0.05] soglia_caine_superata=sì" in message


# ---------------------------------------------------------------------------
# Rain numbers
# ---------------------------------------------------------------------------
_EVENT = EventoPioggia(durata_h=7.2, cumulata_mm=145.4, intensita_mm_h=20.66, soglia_mm_h=2.44)
_RAIN_FACTS = [
    {"cumulated_mm": 145, "duration_h": 7, "intensity_mm_h": 20.7, "threshold_intensity_mm_h": 2.4}
]


def test_the_rain_event_reaches_the_model_and_the_facts() -> None:
    meteo = MeteoBreakdown(
        caine_excess=0.3, caine_norm=0.3, api_factor=0.5, soil_factor=0.5, evento_pioggia=_EVENT
    )
    assessment = _assessment(meteo_terms=meteo)
    assert rain_facts(assessment) == _RAIN_FACTS
    assert rain_facts(_assessment()) == []
    assert _hazard_notes(assessment.top_cells[0]) == (
        " soglia_caine_superata=sì pioggia_evento_mm=145 durata_evento_h=7 "
        "intensita_evento_mm_h=20.7 intensita_di_soglia_mm_h=2.4"
    )


def test_the_rain_numbers_of_the_story_are_checked_against_the_event() -> None:
    message = "Celle: 340; high+: 12"
    with structlog.testing.capture_logs() as logs:
        check_rain("Sono caduti 145 mm in 7 ore, su 340 celle.", _RAIN_FACTS, message)
        assert logs == []
        check_rain("Sono caduti 99 mm in 7 ore.", _RAIN_FACTS, message)
        check_rain("Sono caduti 99 mm.", [], message)
        # The citations are not the story.
        check_rain("Caddero 145 mm.\n\n**Fonti**\n- Rossi 2010, 88 mm", _RAIN_FACTS, message)
    assert [e["event"] for e in logs] == ["briefing.pioggia.numeri_non_trovati"]
    assert logs[0]["numeri"] == ["99 mm"]


def test_a_date_in_the_text_does_not_stop_the_story() -> None:
    # Since limen-core 0.12 (the shared checker of limen-common) a date is
    # read, not refused: «10.10» of «10.10.26» is reported as a number not in
    # the facts. A warning, never an error; the 145 mm is found.
    with structlog.testing.capture_logs() as logs:
        check_rain("Sono caduti 145 mm il 10.10.26.", [{"cumulated_mm": 145}], "")
    assert [(e["event"], e.get("numeri")) for e in logs] == [
        ("briefing.pioggia.numeri_non_trovati", ["10.10"])
    ]


def test_a_text_the_check_cannot_read_does_not_stop_the_story(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable(*_: object, **__: object) -> list[object]:
        raise ValueError("could not convert string to float")

    monkeypatch.setattr(briefing, "check_rain_text", unreadable)
    with structlog.testing.capture_logs() as logs:
        check_rain("Sono caduti 145 mm.", [{"cumulated_mm": 145}], "")
    assert [e["event"] for e in logs] == ["briefing.pioggia.controllo_fallito"]


async def test_the_briefing_warns_on_a_rain_number_and_keeps_the_text() -> None:
    meteo = MeteoBreakdown(
        caine_excess=0.3, caine_norm=0.3, api_factor=0.5, soil_factor=0.5, evento_pioggia=_EVENT
    )
    text = "Sono caduti 99 mm in 7 ore. " + _words(230)
    with structlog.testing.capture_logs() as logs:
        out = await BriefingAgent(_Recorder(text), **NO_IFFI).brief(_assessment(meteo_terms=meteo))
    assert out == text
    assert "briefing.pioggia.numeri_non_trovati" in [e["event"] for e in logs]


# ---------------------------------------------------------------------------
# IFFI reliability
# ---------------------------------------------------------------------------
def test_the_region_codes_are_the_istat_regions() -> None:
    assert sorted(ITALIAN_REGION_CODES.values()) == list(range(1, 21))
    slugs = {"it-" + r.lower().replace("'", "-").replace(" ", "-") for r in REGIONS}
    assert slugs == set(ITALIAN_REGION_CODES)
    assert region_code("it-puglia") == 16
    assert region_code("aoi-test") is None


def test_the_landslide_briefing_gets_the_reliability_of_the_region() -> None:
    note = iffi_reliability_note(_empty("it-puglia", HazardType.LANDSLIDE))
    assert "Affidabilità dell'inventario IFFI: In questa regione IFFI censisce" in note
    assert iffi_reliability_note(_empty("it-puglia", HazardType.FLOOD)) == ""
    assert iffi_reliability_note(_empty("non-una-regione", HazardType.LANDSLIDE)) == ""
    # An application with its own AOIs passes its own lookup.
    custom = iffi_reliability_note(
        _empty("puglia-custom", HazardType.LANDSLIDE), region_code=lambda _aoi: 16
    )
    assert custom == note


def test_the_iffi_reading_has_no_misattributed_numbers() -> None:
    for region in ("it-puglia", "it-liguria", "it-sicilia", "it-sardegna"):
        a = region_iffi_reliability(_empty(region, HazardType.LANDSLIDE))
        assert a is not None
        assert misattributed_numbers(a.lettura, a.model_dump()) == []
        assert misattributed_numbers(a.lettura_en, a.model_dump()) == []


def test_the_landslide_briefing_cites_the_iffi_source_and_checks_the_numbers() -> None:
    a = region_iffi_reliability(_empty("it-puglia", HazardType.LANDSLIDE))
    assert a is not None
    text = with_idrogeo_source("Un racconto senza numeri.", a, "messaggio")
    assert text.endswith(f"**Fonti**\n- {a.fonte}")
    # With a sources block already there, the line goes there, once.
    with_block = with_idrogeo_source("Racconto.\n\n**Fonti**\n- Altro", a, "m")
    assert with_block == f"Racconto.\n\n**Fonti**\n- Altro\n- {a.fonte}"
    assert with_idrogeo_source(with_block, a, "m") == with_block
    assert with_idrogeo_source("Racconto.", None, "m") == "Racconto."
    with structlog.testing.capture_logs() as logs:
        with_idrogeo_source(f"In Puglia IFFI censisce {a.frane_al_giorno} frane.", a, "m")
        with_idrogeo_source("In Puglia vivono 987654 abitanti.", a, "m")
    events = [e["event"] for e in logs]
    assert events == [
        "briefing.idrogeo.numeri_attribuiti_male",
        "briefing.idrogeo.numeri_non_trovati",
    ]
    assert set(logs[0]["numeri"][0]) == {"detto", "di", "nei_fatti"}
    assert logs[1]["numeri"] == ["987654"]


async def test_the_landslide_briefing_of_a_region_ends_with_the_iffi_source() -> None:
    a = region_iffi_reliability(_empty("it-puglia", HazardType.LANDSLIDE))
    assert a is not None
    client = _Recorder(_words(230))
    out = await BriefingAgent(client).brief(_assessment("it-puglia"))
    assert "Affidabilità dell'inventario IFFI" in client.messages[0][1].content
    assert out.endswith(f"\n\n**Fonti**\n- {a.fonte}")


# ---------------------------------------------------------------------------
# Briefing with the KG grounding
# ---------------------------------------------------------------------------
class _StubCache:
    def __init__(self) -> None:
        self.store: dict[str, Any] = {}

    async def get_json(self, key: str) -> Any | None:
        return self.store.get(key)

    async def set_json(self, key: str, value: Any, *, ttl_seconds: int) -> None:
        self.store[key] = value


class _SlowKg:
    def __init__(self, delay_seconds: float) -> None:
        self.delay = delay_seconds

    async def query(self, query: GroundingQuery) -> GroundingResult:
        await asyncio.sleep(self.delay)
        return GroundingResult(query=query, passages=())


class _OkKg:
    def __init__(self) -> None:
        self.queries: list[GroundingQuery] = []

    async def query(self, query: GroundingQuery) -> GroundingResult:
        self.queries.append(query)
        return GroundingResult(
            query=query,
            passages=(
                Passage(
                    source="doi://caine-1980",
                    title=f"Threshold paper for {query.region}",
                    snippet="Empirical I-D threshold...",
                    citation="Caine 1980; Brunetti et al. 2010",
                    score=0.92,
                ),
            ),
        )


class _BrokenGrounding(GroundingService):
    async def ground(self, query: GroundingQuery) -> GroundingResult:
        raise RuntimeError("kg exploded")


def _analysis(driver: str = "meteo_trigger") -> RiskAnalysis:
    return RiskAnalysis.model_validate(
        {"driver": driver, "anomalies": [], "attention_window_hours": 24, "confidence": 0.78}
    )


def _service(client: Any, **kw: Any) -> GroundingService:
    return GroundingService(client=client, cache=_StubCache(), **kw)


async def test_briefing_without_grounding_carries_no_citations() -> None:
    agent = BriefingAgent(_Recorder(_words(300)), grounding=None, **NO_IFFI)
    assert "Fonti" not in await agent.brief(_assessment("it-puglia"), analysis=_analysis())


async def test_briefing_with_grounding_appends_citation() -> None:
    kg = _OkKg()
    agent = BriefingAgent(
        _Recorder(_words(300)), grounding=_service(kg, timeout_seconds=2.0, top_k=2), **NO_IFFI
    )
    with structlog.testing.capture_logs() as logs:
        text = await agent.brief(_assessment("it-puglia"), analysis=_analysis())
    assert text.endswith(
        "\n\n**Fonti**\n- Threshold paper for it-puglia — Caine 1980; Brunetti et al. 2010"
    )
    assert kg.queries == [GroundingQuery(region="it-puglia", mechanism="meteo_trigger", top_k=2)]
    assert {"event": "briefing.grounding.cited", "passages": 1, "log_level": "info"} in logs


async def test_briefing_with_kg_timeout_emits_without_citations() -> None:
    service = _service(_SlowKg(delay_seconds=5.0), timeout_seconds=0.05)
    agent = BriefingAgent(_Recorder(_words(300)), grounding=service, **NO_IFFI)
    start = time.monotonic()
    with structlog.testing.capture_logs() as logs:
        text = await agent.brief(_assessment("it-puglia"), analysis=_analysis())
    assert time.monotonic() - start < 1.0
    assert "Fonti" not in text
    assert "briefing.grounding.no_citations" in [e["event"] for e in logs]


async def test_briefing_with_kg_disabled_or_no_analysis_has_no_citations() -> None:
    disabled = BriefingAgent(
        _Recorder(_words(300)), grounding=_service(_OkKg(), enabled=False), **NO_IFFI
    )
    assert "Fonti" not in await disabled.brief(_assessment("it-puglia"), analysis=_analysis())
    kg = _OkKg()
    no_analysis = BriefingAgent(_Recorder(_words(300)), grounding=_service(kg), **NO_IFFI)
    assert "Fonti" not in await no_analysis.brief(_assessment("it-puglia"), analysis=None)
    assert kg.queries == []


async def test_a_failing_grounding_leaves_the_story_alone() -> None:
    broken = BriefingAgent(
        _Recorder(_words(300)), grounding=_BrokenGrounding(client=_OkKg(), cache=_StubCache())
    )
    flood_driver = BriefingAgent(_Recorder(_words(300)), grounding=_service(_OkKg()), **NO_IFFI)
    with structlog.testing.capture_logs() as logs:
        text = await broken.brief(_assessment("aoi-x"), analysis=_analysis())
        # A flood driver is not a mechanism of the KG: the query cannot be built.
        flood = await flood_driver.brief(_assessment("aoi-x"), analysis=_analysis("pluvial_rain"))
    assert text == flood == _words(300)
    events = [e["event"] for e in logs]
    assert "briefing.grounding_error" in events
    assert "briefing.grounding_task_error" in events


async def test_kg_failure_does_not_block_llm_path() -> None:
    """If the LLM call raises, the KG task is cancelled and we fall back fast."""
    service = _service(_SlowKg(delay_seconds=5.0), timeout_seconds=5.0)
    agent = BriefingAgent(_Recorder(RuntimeError("LLM unreachable")), grounding=service)
    start = time.monotonic()
    text = await agent.brief(_assessment("it-puglia"), analysis=_analysis())
    assert "riassunto deterministico" in text
    assert time.monotonic() - start < 1.0


@pytest.mark.parametrize("answers", [["corto", "corto"], ["corto", RuntimeError("down")]])
async def test_a_fallback_after_retry_cancels_the_grounding(answers: list[Any]) -> None:
    class _Seq:
        model = "seq"

        async def chat(self, messages: Sequence[ChatMessage], **_: Any) -> str:
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return str(answer)

    service = _service(_SlowKg(delay_seconds=5.0), timeout_seconds=5.0)
    start = time.monotonic()
    text = await BriefingAgent(_Seq(), grounding=service).brief(
        _assessment("it-puglia"), analysis=_analysis()
    )
    assert "riassunto deterministico" in text
    assert time.monotonic() - start < 1.0


async def test_run_grounding_without_a_service_is_empty() -> None:
    agent = BriefingAgent(StubChatClient())
    result = await agent._run_grounding(assessment=_assessment(), analysis=_analysis())
    assert result.is_empty


# ---------------------------------------------------------------------------
# StoryTranslator
# ---------------------------------------------------------------------------
_IT = "Su 23.214 aree, 57 sono in classe alta; il punteggio massimo è 0,45 nelle prossime 72 ore."
_EN = "Of 23,214 areas, 57 are in the high class; the highest score is 0.45 over the next 72 hours."


def _translation(text: str, anomalies: list[str]) -> str:
    return json.dumps({"testo": text, "anomalies": anomalies})


def test_numbers_are_read_with_the_conventions_of_the_language() -> None:
    assert numbers(_IT, "it") == [Decimal("23214"), Decimal("57"), Decimal("0.45"), Decimal("72")]
    assert numbers(_EN, "en") == numbers(_IT, "it")


def test_italian_stories_with_the_decimal_dot_match() -> None:
    """The model writes Italian scores with the dot (``0.374``) and «combustibile
    1.000» for 1.0: both readings hold."""
    it = "FWI costante a 0.374, pendenza 0.549-0.661, combustibile 1.000, 14.078 celle."
    en = "FWI constant at 0.374, slope 0.549-0.661, fuel 1, 14,078 cells."
    assert same_numbers(it, en)
    assert not same_numbers(it, en.replace("0.374", "0.375"))


def test_a_number_changed_added_or_lost_does_not_match() -> None:
    assert same_numbers(_IT, _EN)
    assert not same_numbers(_IT, _EN.replace("57", "58"))
    assert not same_numbers(_IT, _EN + " In 2024.")
    assert not same_numbers(_IT, _EN.replace(" over the next 72 hours", ""))


async def test_a_faithful_translation_is_accepted_with_the_anomalies() -> None:
    client = _Recorder(_translation(_EN, ["2 isolated cells"]))
    out = await StoryTranslator(client).translate(_IT, ["2 celle isolate"])
    assert out is not None
    assert out.testo == _EN
    assert out.anomalies == ["2 isolated cells"]
    system, user = client.messages[0]
    assert "TESTO:\n" in user.content and '["2 celle isolate"]' in user.content
    assert system.content.strip()


async def test_different_numbers_broken_json_or_model_down_give_none() -> None:
    wrong = _translation(_EN.replace("0.45", "0.5"), [])
    with structlog.testing.capture_logs() as logs:
        for answer in (wrong, "non è json", RuntimeError("gateway giù")):
            assert await StoryTranslator(_Recorder(answer)).translate(_IT, []) is None
    assert [e["event"] for e in logs] == [
        "traduzione.numeri_diversi",
        "traduzione.non_valida",
        "traduzione.chat_error",
    ]
    # Anomalies lost on the way: the translation is not complete.
    lost = _translation(_EN, [])
    assert await StoryTranslator(_Recorder(lost)).translate(_IT, ["2 celle"]) is None


# ---------------------------------------------------------------------------
# The data-quality paragraph
# ---------------------------------------------------------------------------
LINES = [
    "**limen-hourly-monitoring** è fermo in 20 ambiti (it-puglia, …): ultimo successo 15 h fa, "
    "di solito gira ogni 1 h.",
    "**limen-nowcast** è fallito 3 volte nelle ultime 24 ore, l'ultima alle 02:40 UTC: "
    "«column c.land_cover does not exist».",
]


async def test_the_paragraph_that_repeats_the_figures_passes() -> None:
    text = (
        "Lo sweep orario limen-hourly-monitoring è fermo da 15 h su 20 ambiti; "
        "il nowcast fallisce perché manca la colonna land_cover: è lo schema da controllare."
    )
    client = StubChatClient(canned_responses=[f"  {text}\n"])
    assert await rephrase_data_quality(client, LINES) == text
    (call,) = client.calls
    assert "Nessun numero nuovo" in call[0].content
    assert LINES[1] in call[1].content


async def test_an_invented_number_discards_the_paragraph() -> None:
    client = StubChatClient(canned_responses=["Lo sweep è fermo da 16 h su tutte le regioni."])
    with structlog.testing.capture_logs() as logs:
        assert await rephrase_data_quality(client, LINES) is None
    assert logs[0]["event"] == "qualita_dati.ai_numeri"


async def test_a_model_that_does_not_answer_leaves_the_lines() -> None:
    assert await rephrase_data_quality(_Recorder(RuntimeError("tetto")), LINES) is None
    assert await rephrase_data_quality(StubChatClient(canned_responses=["  "]), LINES) is None


def test_leaving_a_figure_out_is_fine_changing_it_is_not() -> None:
    assert numbers_within("fermo da ore", "fermo da 15 h")
    assert numbers_within("ultimo alle 02:40", "l'ultima alle 02:40 UTC")
    assert not numbers_within("fermo da 1,5 giorni", "fermo da 15 h")
