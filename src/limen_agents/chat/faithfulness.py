"""The reviewer: is the model's explanation faithful to the data it came from?

Two checks, in this order:

1. **deterministic** (:mod:`limen_agents.checks`): every number of the text
   must be in the message the model received, plus the rules of the prompt
   (length, no lists, no alarm terms). It costs nothing and never errs;
2. **a second model**, different from the one that wrote, for what a regex
   does not see: a wrong cause, an invented place, a future event given as
   certain. The reviewer runs on Anthropic Message Batches: nobody waits
   for the verdict, and in a batch it costs half.

The reviewer touches nothing: it rewrites neither the text nor, least of
all, the numbers. It writes a verdict next to the explanation and a warning
in the logs, and a person decides what to do with it. A reviewer that does
not answer leaves the verdict ``None`` — never "faithful" by default.

Needs the ``providers`` extra (the Anthropic SDK), imported when a
:class:`FaithfulnessReviewer` is built.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from limen_agents.chat.registry import read_prompt
from limen_agents.checks import BriefingEval, allowed_numbers_from_text, evaluate_briefing
from limen_agents.grounding.format import without_citations

if TYPE_CHECKING:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages import MessageBatchIndividualResponse

log = structlog.get_logger(__name__)


def _load_system_prompt() -> str:
    return read_prompt("fedelta.it.md")


class Verdict(BaseModel):
    """The JSON the reviewer returns: the field names are the prompt's contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fedele: bool
    problemi: list[str] = Field(default_factory=list, max_length=5)


def check_numbers(text: str, message: str) -> BriefingEval:
    """The deterministic check, on the story without its citations."""
    return evaluate_briefing(
        without_citations(text), allowed_numbers=allowed_numbers_from_text(message)
    )


@dataclass(frozen=True, slots=True)
class Review:
    """The verdicts, in the same order as the pairs, and what they cost."""

    verdicts: list[Verdict | None]
    batch_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


class FaithfulnessReviewer:
    """The second model, on the whole sample in a single batch."""

    def __init__(
        self,
        *,
        api_key: SecretStr,
        model: str,
        max_wait_s: float,
        poll_interval_s: float = 60.0,
    ) -> None:
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(api_key=api_key.get_secret_value())
        self._model = model
        self._max_wait_s = max_wait_s
        self._poll_interval_s = poll_interval_s

    async def review(self, pairs: Sequence[tuple[str, str]]) -> Review:
        """A verdict for each ``(text, message)``, in the same order.

        ``None`` where the reviewer gave none: a batch that does not start,
        that does not end within the wait, a request in error or a refusal.
        No second attempt: a missing verdict is acceptable information — the
        deterministic check is already there.
        """
        import anthropic

        verdicts: list[Verdict | None] = [None] * len(pairs)
        batch_id: str | None = None
        tokens_in = tokens_out = 0
        try:
            batch = await self._client.messages.batches.create(
                requests=[
                    {"custom_id": f"s{i}", "params": self._params(text, message)}
                    for i, (text, message) in enumerate(pairs)
                ]
            )
            batch_id = batch.id
            deadline = time.monotonic() + self._max_wait_s
            while batch.processing_status != "ended":
                if time.monotonic() >= deadline:
                    log.warning("fedelta.batch_scaduto", batch_id=batch.id)
                    # Requests already finished are paid even when cancelling:
                    # their cost comes with the results, not read here.
                    await self._client.messages.batches.cancel(batch.id)
                    return Review(verdicts, batch_id)
                await asyncio.sleep(self._poll_interval_s)
                batch = await self._client.messages.batches.retrieve(batch.id)
            async for r in await self._client.messages.batches.results(batch.id):
                verdicts[int(r.custom_id[1:])] = _verdict(r)
                if r.result.type == "succeeded":
                    tokens_in += r.result.message.usage.input_tokens
                    tokens_out += r.result.message.usage.output_tokens
            log.info(
                "fedelta.usage",
                batch_id=batch.id,
                model=self._model,
                richieste=len(pairs),
                input_tokens=tokens_in,
                output_tokens=tokens_out,
            )
        except anthropic.APIError as exc:
            log.warning(
                "fedelta.revisore_non_risponde",
                error=str(exc),
                error_type=type(exc).__name__,
            )
        return Review(verdicts, batch_id, tokens_in, tokens_out)

    def _params(self, text: str, message: str) -> MessageCreateParamsNonStreaming:
        return {
            "model": self._model,
            # Thinking counts against the ceiling: 400 tokens are enough for
            # the JSON, not for the reasoning before it.
            "max_tokens": 16000,
            "system": _load_system_prompt(),
            "messages": [
                {
                    "role": "user",
                    "content": f"DATI:\n{message}\n\nTESTO:\n{without_citations(text)}",
                }
            ],
            "output_config": {"format": {"type": "json_schema", "schema": _SCHEMA}},
        }


# The ceiling of five problems stays with `Verdict`: the structured-output
# schema does not accept `maxItems`.
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "fedele": {"type": "boolean"},
        "problemi": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["fedele", "problemi"],
    "additionalProperties": False,
}


def _verdict(r: MessageBatchIndividualResponse) -> Verdict | None:
    if r.result.type != "succeeded":
        log.warning("fedelta.richiesta_fallita", esito=r.result.type)
        return None
    msg = r.result.message
    raw = next((b.text for b in msg.content if b.type == "text"), None)
    if msg.stop_reason != "end_turn" or raw is None:
        log.warning("fedelta.giudizio_mancante", stop_reason=msg.stop_reason)
        return None
    try:
        return Verdict.model_validate_json(raw)
    except ValidationError as exc:
        log.warning("fedelta.giudizio_non_valido", error=str(exc), raw=raw[:300])
        return None


__all__ = ["FaithfulnessReviewer", "Review", "Verdict", "check_numbers"]
