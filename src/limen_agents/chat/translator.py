"""The English translation of the regional explanations, checked on its numbers.

The Italian story is written by the model from the engine's numbers; the
English one is its translation, not a second draft: a second story from the
same data would cost twice the input tokens and could say different things
in two languages. Translating costs a fraction, and the content stays one.

The translation is no more authoritative than the original, and it is
accepted only if it carries **exactly** the same numbers: a value changed,
added or lost is the fault that matters, because it is the only one a reader
does not see. The comparison reads numbers by language — ``23.214`` and
``0,45`` in Italian are ``23,214`` and ``0.45`` in English — because the
check of Italian stories (:func:`limen_agents.chat.faithfulness.check_numbers`)
would take ``23,214`` for an invented number.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

import structlog
from pydantic import BaseModel, ConfigDict, ValidationError

from limen_agents.chat.registry import read_prompt
from limen_agents.llm.base import ChatClient, ChatMessage

log = structlog.get_logger(__name__)

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


class Translation(BaseModel):
    """The JSON the model returns: the field names are the prompt's contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    testo: str
    anomalies: list[str]


def _system_prompt() -> str:
    return read_prompt("traduzione.en.md")


def numbers(text: str, language: str) -> list[Decimal]:
    """The numbers of a text, read with the conventions of its language.

    The thousands separator of the language (the dot in Italian, the comma
    in English) counts as such only before exactly three digits; otherwise
    it is a decimal. So ``0.81``, which Italian texts sometimes write with
    the dot, stays 0.81 and does not become 81.
    """
    thousands = "." if language == "it" else ","
    out: list[Decimal] = []
    for m in _NUMBER.finditer(text):
        pieces = re.split(r"([.,])", m.group(0))
        digits = pieces[0]
        for sep, group in zip(pieces[1::2], pieces[2::2], strict=True):
            digits += group if sep == thousands and len(group) == 3 else "." + group
        try:
            out.append(Decimal(digits).normalize())
        except InvalidOperation:
            continue
    return out


def readings(token: str) -> frozenset[Decimal]:
    """The values a written number can have, in either of the two languages.

    The model's stories follow no convention: in Italian they often write
    scores with the dot, copied from the data (``0.374``, «combustibile
    1.000» for 1.0). A separator followed by three digits can therefore be
    a thousands separator or a decimal point, and both readings hold; a
    leading ``0`` never carries thousands.
    """
    pieces = re.split(r"[.,]", token)
    out: set[Decimal] = set()
    head, groups = pieces[0], pieces[1:]
    if not groups:
        return frozenset({Decimal(head).normalize()})
    if head != "0" and len(head) <= 3 and all(len(g) == 3 for g in groups):
        out.add(Decimal(head + "".join(groups)).normalize())
    if all(len(g) == 3 for g in groups[:-1]) and (len(groups) == 1 or head != "0"):
        out.add(Decimal(head + "".join(groups[:-1]) + "." + groups[-1]).normalize())
    return frozenset(out)


def same_numbers(italian: str, english: str) -> bool:
    """The same numbers, with the same repetitions, in any order.

    Every number of the translation must match one of the original with at
    least one reading in common, and neither text may have more.
    """
    original = [readings(m.group(0)) for m in _NUMBER.finditer(italian)]
    rendered = [readings(m.group(0)) for m in _NUMBER.finditer(english)]
    if len(original) != len(rendered):
        return False
    free = list(original)
    # The most constrained first: a number with a single reading must not
    # lose its match to one that has two.
    for values in sorted(rendered, key=len):
        k = next((k for k, cand in enumerate(free) if cand & values), None)
        if k is None:
            return False
        free.pop(k)
    return True


def numbers_within(text: str, source: str) -> bool:
    """Every number of ``text`` is one of ``source``: some may be left out, none added.

    For texts that summarise instead of translating (the data-quality
    summary): leaving a figure out is fine, changing or inventing one is not.
    """
    values = [readings(m.group(0)) for m in _NUMBER.finditer(source)]
    return all(any(readings(m.group(0)) & v for v in values) for m in _NUMBER.finditer(text))


class StoryTranslator:
    """Translates an explanation and the anomalies of its analysis into English."""

    def __init__(self, client: ChatClient) -> None:
        self._client = client

    async def translate(self, text: str, anomalies: list[str]) -> Translation | None:
        """The translation, or ``None`` if the model did not give a faithful one."""
        messages = [
            ChatMessage(role="system", content=_system_prompt()),
            ChatMessage(
                role="user",
                content=f"TESTO:\n{text}\n\nANOMALIE:\n{json.dumps(anomalies, ensure_ascii=False)}",
            ),
        ]
        try:
            raw = await self._client.chat(messages, response_format="json_object")
        except Exception as exc:
            log.warning("traduzione.chat_error", error=str(exc), error_type=type(exc).__name__)
            return None
        try:
            translated = Translation.model_validate_json(raw)
        except (ValidationError, json.JSONDecodeError) as exc:
            log.warning("traduzione.non_valida", error=str(exc), raw=raw[:300])
            return None
        original = " ".join([text, *anomalies])
        rendered = " ".join([translated.testo, *translated.anomalies])
        if len(translated.anomalies) != len(anomalies) or not same_numbers(original, rendered):
            log.warning(
                "traduzione.numeri_diversi",
                italiano=[str(n) for n in numbers(original, "it")],
                inglese=[str(n) for n in numbers(rendered, "en")],
            )
            return None
        return translated


__all__ = [
    "StoryTranslator",
    "Translation",
    "numbers",
    "numbers_within",
    "readings",
    "same_numbers",
]
