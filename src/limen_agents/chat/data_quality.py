"""The nightly data-quality summary, put into words by the model.

The lines of the summary are written by code (in Limen), and they stay in the
report: the model makes them a paragraph for whoever reads in the morning —
what is broken, since when, what to look at first — and does not replace
them. The rule of every Limen text holds: the model writes words, never
numbers. A paragraph with a figure the lines do not contain is discarded,
and the report goes out with the lines alone.
"""

from __future__ import annotations

from collections.abc import Sequence

import structlog

from limen_agents.chat.registry import read_prompt
from limen_agents.chat.translator import numbers_within
from limen_agents.llm.base import ChatClient, ChatMessage

log = structlog.get_logger(__name__)

#: The prompt asks for at most 120 words: the margin covers Italian.
_MAX_TOKENS = 400


def _system_prompt() -> str:
    return read_prompt("qualita_dati.it.md")


async def rephrase_data_quality(client: ChatClient, lines: Sequence[str]) -> str | None:
    """The paragraph, or ``None`` if the model does not answer or adds a number of its own."""
    listing = "\n".join(f"- {r}" for r in lines)
    messages = [
        ChatMessage(role="system", content=_system_prompt()),
        ChatMessage(role="user", content=listing),
    ]
    try:
        answer = await client.chat(messages, max_tokens=_MAX_TOKENS)
    except Exception as exc:
        log.warning("qualita_dati.ai_errore", error=str(exc), error_type=type(exc).__name__)
        return None
    paragraph = " ".join(answer.split())
    if not paragraph:
        return None
    if not numbers_within(paragraph, listing):
        log.warning("qualita_dati.ai_numeri", testo=paragraph[:300])
        return None
    return paragraph


__all__ = ["rephrase_data_quality"]
