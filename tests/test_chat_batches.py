"""The two agents on Anthropic Message Batches: the faithfulness reviewer and the event extractor.

The batches API is replaced by a fake with the same shape; no network.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
import structlog
from limen_core.models.hazard import HazardType
from pydantic import SecretStr

from limen_agents.chat import Headline
from limen_agents.chat.event_extractor import (
    _SCHEMA,
    HAZARD_NAME_IT,
    BatchUsage,
    EventExtractor,
    ExtractedEvent,
    _events,
    _response_text,
    headline_list,
)
from limen_agents.chat.faithfulness import FaithfulnessReviewer, Review, Verdict, check_numbers
from limen_agents.checks import allowed_numbers_from_text

MESSAGE = (
    "Aoi: it-basilicata\nPericolo: landslide\nCelle: 23214; high+: 41; "
    "distribuzione: {'Low': 20000, 'Moderate': 3173, 'High': 41}\n"
    "Top cells:\n- it-basilicata|1|2 score=0.734 level=High driver=[s=0.95, m=0.41]"
)


def _words(n: int) -> str:
    return " ".join(["parola"] * n)


def _answer(custom_id: str, text: str | None, *, stop: str = "end_turn") -> Any:
    content: list[Any] = [SimpleNamespace(type="thinking", thinking="")]
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    usage = SimpleNamespace(input_tokens=1500, output_tokens=300)
    message = SimpleNamespace(content=content, stop_reason=stop, usage=usage)
    return SimpleNamespace(
        custom_id=custom_id, result=SimpleNamespace(type="succeeded", message=message)
    )


def _errored(custom_id: str) -> Any:
    return SimpleNamespace(custom_id=custom_id, result=SimpleNamespace(type="errored"))


class _Batches:
    """The part of `client.messages.batches` the agents use."""

    def __init__(
        self, results: list[Any], *, rounds: int = 0, error: Exception | None = None
    ) -> None:
        self.outcomes = results
        self.rounds = rounds
        self.error = error
        self.requests: list[Any] = []
        self.cancelled = False

    def _batch(self) -> SimpleNamespace:
        return SimpleNamespace(
            id="b1", processing_status="ended" if self.rounds <= 0 else "in_progress"
        )

    async def create(self, *, requests: list[Any]) -> SimpleNamespace:
        if self.error is not None:
            raise self.error
        self.requests = requests
        return self._batch()

    async def retrieve(self, _id: str) -> SimpleNamespace:
        self.rounds -= 1
        return self._batch()

    async def cancel(self, _id: str) -> None:
        self.cancelled = True

    async def results(self, _id: str) -> AsyncIterator[Any]:
        async def _gen() -> AsyncIterator[Any]:
            for r in self.outcomes:
                yield r

        return _gen()


def _fake(batches: _Batches) -> Any:
    return cast(Any, SimpleNamespace(messages=SimpleNamespace(batches=batches)))


def _api_error() -> Exception:
    import anthropic

    return anthropic.APIConnectionError(request=httpx.Request("POST", "https://x"))


# ---------------------------------------------------------------------------
# FaithfulnessReviewer
# ---------------------------------------------------------------------------
def test_the_numbers_of_the_message_are_allowed_also_the_italian_way() -> None:
    allowed = allowed_numbers_from_text(MESSAGE)
    assert {"41", "0,73", "0.73"} <= allowed
    text = f"Su 23.214 aree, 41 sono in classe alta. {_words(160)}"
    assert check_numbers(text, MESSAGE).unknown_numbers == []


def test_an_invented_number_shows() -> None:
    text = f"Su 23.214 aree, 57 sono in classe alta. {_words(160)}"
    assert check_numbers(text, MESSAGE).unknown_numbers == ["57"]


def test_citations_do_not_count() -> None:
    text = f"Su 23.214 aree, 41 in classe alta. {_words(160)}\n\n**Fonti**\n- Guzzetti 2008, p. 98"
    assert check_numbers(text, MESSAGE).unknown_numbers == []


def _reviewer(batches: _Batches, *, max_wait_s: float = 60.0) -> FaithfulnessReviewer:
    r = FaithfulnessReviewer(
        api_key=SecretStr("sk-test"), model="claude-sonnet-5-5", max_wait_s=max_wait_s
    )
    r._poll_interval_s = 0.0
    r._client = _fake(batches)
    return r


async def test_the_reviewer_reads_its_json_in_the_right_order() -> None:
    # The results of a batch come in any order: the custom_ids count.
    batches = _Batches(
        [
            _answer("s1", '{"fedele": true, "problemi": []}'),
            _answer("s0", '{"fedele": false, "problemi": ["la pioggia"]}'),
        ],
        rounds=2,
    )
    r = await _reviewer(batches).review([("t0", MESSAGE), ("t1\n\n**Fonti**\n- X 1999", MESSAGE)])
    v = r.verdicts
    assert (r.batch_id, r.input_tokens, r.output_tokens) == ("b1", 3000, 600)
    assert v[0] is not None and v[0].fedele is False and v[0].problemi == ["la pioggia"]
    assert v[1] is not None and v[1].fedele is True
    params = batches.requests[0]["params"]
    assert params["model"] == "claude-sonnet-5-5"
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in params
    assert params["messages"][0]["content"] == f"DATI:\n{MESSAGE}\n\nTESTO:\nt0"
    assert batches.requests[1]["params"]["messages"][0]["content"].endswith("TESTO:\nt1")


async def test_the_reviewer_says_what_it_consumed() -> None:
    batches = _Batches(
        [
            _answer("s0", '{"fedele": true, "problemi": []}'),
            _answer("s1", '{"fedele": true, "problemi": []}'),
            _errored("s2"),
        ]
    )
    with structlog.testing.capture_logs() as logs:
        await _reviewer(batches).review([("a", MESSAGE), ("b", MESSAGE), ("c", MESSAGE)])
    usage = next(e for e in logs if e["event"] == "fedelta.usage")
    assert usage["input_tokens"] == 3000 and usage["output_tokens"] == 600
    assert usage["richieste"] == 3 and usage["model"] == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    ("result", "event"),
    [
        (_answer("s0", "non è json"), "fedelta.giudizio_non_valido"),
        (
            _answer("s0", '{"fedele": true, "problemi": ["1", "2", "3", "4", "5", "6"]}'),
            "fedelta.giudizio_non_valido",
        ),
        (_answer("s0", None, stop="refusal"), "fedelta.giudizio_mancante"),
        (_answer("s0", '{"fedele": tr', stop="max_tokens"), "fedelta.giudizio_mancante"),
        (_errored("s0"), "fedelta.richiesta_fallita"),
    ],
)
async def test_a_reviewer_that_does_not_answer_does_not_acquit(result: Any, event: str) -> None:
    with structlog.testing.capture_logs() as logs:
        review = await _reviewer(_Batches([result])).review([("t", MESSAGE)])
    assert review.verdicts == [None]
    assert logs[0]["event"] == event


async def test_a_batch_that_does_not_start_does_not_acquit() -> None:
    batches = _Batches([], error=_api_error())
    with structlog.testing.capture_logs() as logs:
        r = await _reviewer(batches).review([("a", MESSAGE), ("b", MESSAGE)])
    assert r == Review([None, None])
    assert logs[0]["event"] == "fedelta.revisore_non_risponde"


async def test_a_batch_that_does_not_end_is_cancelled() -> None:
    batches = _Batches([_answer("s0", '{"fedele": true, "problemi": []}')], rounds=10**6)
    r = await _reviewer(batches, max_wait_s=0.0).review([("t", MESSAGE)])
    assert r == Review([None], "b1")
    assert batches.cancelled


def test_the_verdict_is_the_json_of_the_prompt() -> None:
    v = Verdict.model_validate_json('{"fedele": false, "problemi": ["x"]}')
    assert v.model_dump() == {"fedele": False, "problemi": ["x"]}


# ---------------------------------------------------------------------------
# EventExtractor
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Headline:
    """The shape of Limen's Google News `Titolo`."""

    titolo: str
    testata: str
    url: str
    pubblicato: datetime


def _event(**kw: object) -> ExtractedEvent:
    base: dict[str, object] = {
        "giorno": date(2026, 10, 28),
        "parte": "ignota",
        "luogo": "ex SS 303 a Lacedonia",
        "comuni": ["Lacedonia"],
        "regione": "Campania",
        "titoli": [0],
    }
    return ExtractedEvent.model_validate(base | kw)


def _extractor(batches: _Batches, *, max_wait_s: float = 60.0) -> EventExtractor:
    e = EventExtractor(
        api_key=SecretStr("sk-test"),
        model="claude-sonnet-5-5",
        max_wait_s=max_wait_s,
        poll_interval_s=0.0,
    )
    e._client = _fake(batches)
    return e


def test_a_frozen_dataclass_is_a_headline() -> None:
    t: Headline = _Headline("x", "y", "u", datetime(2026, 10, 28, tzinfo=UTC))
    assert t.titolo == "x"


def test_the_list_dates_the_headlines_in_italian_time() -> None:
    t = _Headline(
        "Frana a Lacedonia", "Ottopagine", "https://x/1", datetime(2026, 10, 27, 23, 30, tzinfo=UTC)
    )
    assert headline_list([t, t]) == (
        "[0] (Ottopagine, 2026-10-28) Frana a Lacedonia\n"
        "[1] (Ottopagine, 2026-10-28) Frana a Lacedonia"
    )


def test_an_invented_headline_is_not_a_source() -> None:
    raw = (
        '{"eventi": ['
        '{"giorno": "2026-10-28", "parte": "ignota", "luogo": "A", "comuni": ["A"],'
        ' "regione": "Lazio", "titoli": [0, 7]},'
        '{"giorno": "2026-10-28", "parte": "ignota", "luogo": "B", "comuni": ["B"],'
        ' "regione": "Lazio", "titoli": [9]},'
        '{"giorno": "2026-10-28", "parte": "ignota", "luogo": "C", "comuni": [],'
        ' "regione": "Lazio", "titoli": [0]}]}'
    )
    events = _events(_response_text(_answer("landslide", raw)), n_headlines=3)
    assert events is not None
    assert [(e.luogo, e.titoli) for e in events] == [("A", [0])]
    assert _response_text(_answer("landslide", raw, stop="max_tokens")) is None
    assert _response_text(_errored("landslide")) is None
    assert _events(None, 3) is None


def test_the_trigger_comes_from_the_headlines_or_stays_unknown() -> None:
    def raw(extra: str) -> str:
        return (
            '{"eventi": [{"giorno": "2026-10-28", "parte": "ignota", "luogo": "A",'
            f' "comuni": ["A"], "regione": "Lazio", "titoli": [0]{extra}}}]}}'
        )

    said = _events(raw(', "innesco": "pioggia"'), n_headlines=1)
    assert said is not None and said[0].innesco == "pioggia"
    unsaid = _events(raw(""), n_headlines=1)
    assert unsaid is not None and unsaid[0].innesco == "ignoto"
    with structlog.testing.capture_logs() as logs:
        assert _events(raw(', "innesco": "vento"'), n_headlines=1) is None
    assert logs[0]["event"] == "estrattore_eventi.risposta_non_valida"
    event = _SCHEMA["properties"]["eventi"]["items"]
    assert event["properties"]["innesco"]["enum"] == [
        "pioggia",
        "sisma",
        "lavori",
        "altro",
        "ignoto",
    ]
    assert "innesco" in event["required"]


async def test_extract_sends_one_request_per_hazard_with_headlines() -> None:
    t = _Headline("Frana a Melito", "Gazzetta", "u", datetime(2026, 10, 10, 8, tzinfo=UTC))
    raw = (
        '{"eventi": [{"giorno": "2026-10-10", "parte": "mattina", "luogo": "SS106",'
        ' "comuni": ["Melito di Porto Salvo"], "regione": "Calabria", "titoli": [0]}]}'
    )
    batches = _Batches([_answer("landslide", raw), _answer("flood", "rotto")])
    e = _extractor(batches)
    with structlog.testing.capture_logs() as logs:
        out = await e.extract(
            {HazardType.LANDSLIDE: [t], HazardType.FLOOD: [t], HazardType.WILDFIRE: []}
        )
    assert [r["custom_id"] for r in batches.requests] == ["landslide", "flood"]
    params = batches.requests[0]["params"]
    assert params["messages"][0]["content"] == (
        f"PERICOLO: {HAZARD_NAME_IT[HazardType.LANDSLIDE]}\n\nTITOLI:\n{headline_list([t])}"
    )
    assert params["output_config"]["format"]["schema"] is _SCHEMA
    # A hazard without a valid answer has no entry: that is not "no events".
    assert list(out) == [HazardType.LANDSLIDE]
    assert out[HazardType.LANDSLIDE][0].comuni == ["Melito di Porto Salvo"]
    assert e.usage == [BatchUsage("b1", 3000, 600)]
    assert {"event": "estrattore_eventi.usage", "log_level": "info"}.items() <= next(
        x for x in logs if x["event"] == "estrattore_eventi.usage"
    ).items()


async def test_no_headlines_no_batch() -> None:
    batches = _Batches([])
    e = _extractor(batches)
    assert await e.extract({HazardType.LANDSLIDE: []}) == {}
    assert batches.requests == [] and e.usage == []


async def test_confirmation_keeps_only_existing_headlines_and_without_answer_none() -> None:
    t = _Headline("x", "y", "u", datetime(2026, 10, 28, tzinfo=UTC))
    batches = _Batches([_answer("c0", '{"titoli": [1, 5]}'), _answer("c2", "{rotto")])
    e = _extractor(batches)
    cases = [
        (HazardType.LANDSLIDE, _event(), [t, t]),
        (HazardType.LANDSLIDE, _event(), [t]),
        (HazardType.FLOOD, _event(), [t]),
    ]
    with structlog.testing.capture_logs() as logs:
        assert await e.confirm(cases) == [[1], [], []]
    assert batches.requests[0]["params"]["messages"][0]["content"].startswith(
        "EVENTO: frana del 2026-10-28 a ex SS 303 a Lacedonia (Lacedonia; regione Campania)"
    )
    assert "estrattore_eventi.conferma_non_valida" in [x["event"] for x in logs]


async def test_an_expired_and_cancelled_batch_counts_the_tokens_of_the_requests_that_succeeded() -> (
    None
):
    # The batch stays in progress beyond the wait: it is cancelled, the close
    # is awaited, and the request that already succeeded stays paid and read.
    batches = _Batches([_answer("c0", '{"titoli": [1]}')], rounds=1)
    e = _extractor(batches, max_wait_s=0.0)
    texts = await e._run({"c0": cast(Any, {})})
    assert batches.cancelled
    assert texts == {"c0": '{"titoli": [1]}'}
    assert [(c.batch_id, c.input_tokens) for c in e.usage] == [("b1", 1500)]


async def test_a_batch_that_never_closes_after_cancelling_gives_up() -> None:
    batches = _Batches([_answer("c0", '{"titoli": [1]}')], rounds=10**6)
    e = _extractor(batches, max_wait_s=0.0)
    with structlog.testing.capture_logs() as logs:
        assert await e._run({"c0": cast(Any, {})}) == {}
    assert [x["event"] for x in logs] == [
        "estrattore_eventi.batch_scaduto",
        "estrattore_eventi.batch_non_chiuso",
    ]


async def test_an_extractor_that_does_not_answer_gives_nothing() -> None:
    e = _extractor(_Batches([], error=_api_error()))
    with structlog.testing.capture_logs() as logs:
        assert await e._run({"c0": cast(Any, {})}) == {}
    assert logs[0]["event"] == "estrattore_eventi.non_risponde"
