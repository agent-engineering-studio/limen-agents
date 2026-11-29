"""Deterministic faithfulness checks on what a model writes.

The first rule of every agent here: a number in the text must come from the
data the model was given. :func:`unknown_numbers` finds the ones that do not.
:func:`evaluate_briefing` adds the rules of a briefing for the public: a length,
no bullet lists, no alarm terms, no orders to the reader (in Italian, the
language Limen writes in). Pure functions: no model, no I/O.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Structural tokens that legitimately appear without being "assessment
# numbers": monitoring horizons and the API/soil window names.
_STRUCTURAL_NUMBERS = {"7", "24", "28", "30", "48", "60", "72", "90"}

_BANNED_TERMS = ("emergenza", "catastrofe")
_BANNED_IMPERATIVES = ("dovreste", "evacuare", "evacuate")

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|#{1,6}\s)", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class BriefingEval:
    word_count: int
    violations: list[str] = field(default_factory=list)
    unknown_numbers: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violations


def allowed_numbers_from_payload(payload: Any) -> set[str]:
    """Collect every numeric token of an assessment payload, in the textual
    variants a briefing may quote (int, 1dp, 2dp, comma or dot decimals)."""
    out: set[str] = set(_STRUCTURAL_NUMBERS)

    def _add(v: float) -> None:
        for s in (
            f"{v:.2f}",
            f"{v:.1f}",
            f"{v:.0f}",
            str(int(v)) if float(v).is_integer() else None,
        ):
            if s is not None:
                out.add(s)
                out.add(s.replace(".", ","))

    def _walk(node: Any) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, int | float):
            _add(float(node))
        elif isinstance(node, dict):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list | tuple):
            for v in node:
                _walk(v)

    _walk(payload)
    return out


def allowed_numbers_from_text(text: str) -> set[str]:
    """Come :func:`allowed_numbers_from_payload`, ma dal messaggio che il modello
    ha ricevuto: è quello che `spiegazioni_regione.ingresso` conserva."""
    return allowed_numbers_from_payload(
        [float(n.replace(",", ".")) for n in _NUMBER_RE.findall(text)]
    )


# Numeri COMPOSTI scritti in lettere ("settantadue", "ventiquattromila-
# quattrocentosessantaquattro"): vietati — illeggibili, non verificabili
# contro il payload, e l'LLM li sbaglia ("ventiquillemila..."). I numeri
# semplici del parlato naturale ("tre anomalie") restano legittimi:
# serve la composizione di almeno due morfemi numerali.
_NUM_MORPHEME = (
    "uno|due|tre|quattro|cinque|sei|sette|otto|nove|dieci|"
    "undici|dodici|tredici|quattordici|quindici|sedici|"
    "diciassette|diciotto|diciannove|"
    "venti|vent|trenta|trent|quaranta|quarant|cinquanta|cinquant|"
    "sessanta|sessant|settanta|settant|ottanta|ottant|novanta|novant|"
    "cento|cent|mila|mille|milioni|milione|miliardi|miliardo"
)
_SPELLED_NUMBER_RE = re.compile(rf"\b(?:{_NUM_MORPHEME}){{2,}}\b", re.IGNORECASE)
# Le agglutinazioni SGRAMMATICATE dell'LLM ("ventiquillemila...") non
# compongono morfemi validi e sfuggono al pattern sopra: euristica a
# sottostringhe — parola lunga con almeno due morfemi numerali dentro.
_MORPHEME_SUBSTR_RE = re.compile(rf"(?:{_NUM_MORPHEME})", re.IGNORECASE)
_LONG_WORD_RE = re.compile(r"\b\w{12,}\b")


def _garbled_spelled_numbers(text: str) -> list[str]:
    out = []
    for m in _LONG_WORD_RE.finditer(text):
        word = m.group(0)
        hits = {h.group(0).lower() for h in _MORPHEME_SUBSTR_RE.finditer(word)}
        if len(hits) >= 2:
            out.append(word)
    return out


# «23.214 aree»: il punto delle migliaia all'italiana. Il numero è 23214, non
# ventitré virgola due.
_MIGLIAIA_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+$")


def _ammesso(n: str, allowed: set[str]) -> bool:
    if n in allowed or n.replace(",", ".") in allowed:
        return True
    return bool(_MIGLIAIA_RE.match(n)) and n.replace(".", "") in allowed


def evaluate_briefing(
    text: str,
    *,
    allowed_numbers: set[str],
    min_words: int = 150,
    max_words: int = 250,
) -> BriefingEval:
    """Check one briefing against the prompt's binding rules."""
    violations: list[str] = []
    words = len(text.split())
    if not min_words <= words <= max_words:
        violations.append(f"lunghezza {words} parole (richieste {min_words}-{max_words})")

    if _BULLET_RE.search(text):
        violations.append("contiene elenchi puntati o titoli markdown (vietati)")

    spelled = sorted(
        {m.group(0) for m in _SPELLED_NUMBER_RE.finditer(text)}
        | set(_garbled_spelled_numbers(text))
    )
    if spelled:
        violations.append(f"numeri composti scritti in lettere (vietati): {spelled}")

    lower = text.lower()
    for term in _BANNED_TERMS:
        if term in lower:
            violations.append(f"termine di allarme vietato: {term!r}")
    for term in _BANNED_IMPERATIVES:
        if term in lower:
            violations.append(f"imperativo agli operatori vietato: {term!r}")

    unknown = sorted({n for n in _NUMBER_RE.findall(text) if not _ammesso(n, allowed_numbers)})
    if unknown:
        violations.append(f"numeri non presenti nell'assessment: {unknown}")

    return BriefingEval(word_count=words, violations=violations, unknown_numbers=unknown)


def unknown_numbers(text: str, source: str) -> list[str]:
    """The numbers of ``text`` that are not in ``source``, the message the model received."""
    allowed = allowed_numbers_from_text(source)
    return sorted({n for n in _NUMBER_RE.findall(text) if not _ammesso(n, allowed)})


__all__ = [
    "BriefingEval",
    "allowed_numbers_from_payload",
    "allowed_numbers_from_text",
    "evaluate_briefing",
    "unknown_numbers",
]
