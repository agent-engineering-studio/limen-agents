"""A :class:`~limen_agents.llm.base.ChatClient` that keeps a record of a live run.

The suites' checks catch a failing call and fall back: from the outside a
gateway that went down looks like a model that answered badly. The record
tells them apart: every call, every error raised by the client (re-raised as
it was), and the model that really answered when the client says so (an
``effective_model`` attribute, as Limen's gateway client has).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from limen_agents.llm.base import ChatClient, ChatMessage
from limen_agents.llm.budget import BudgetExceededError


@dataclass
class RecordingClient:
    """Wraps ``inner``; ``calls``, ``errors`` and ``answered_by`` grow with each chat.

    ``budget_exceeded`` turns true at the first :class:`BudgetExceededError`:
    from then on the run measures the spending cap, not the model.
    """

    inner: ChatClient
    calls: list[Sequence[ChatMessage]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    answered_by: list[str] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)
    budget_exceeded: bool = False

    @property
    def model(self) -> str:
        return self.inner.model

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: Literal["text", "json_object"] = "text",
    ) -> str:
        if self.budget_exceeded:
            raise BudgetExceededError("spending cap reached earlier in this run")
        self.calls.append(tuple(messages))
        start = time.perf_counter()
        try:
            return await self.inner.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        except Exception as exc:
            self.errors.append(type(exc).__name__)
            self.budget_exceeded |= isinstance(exc, BudgetExceededError)
            raise
        finally:
            self.seconds.append(time.perf_counter() - start)
            answered = getattr(self.inner, "effective_model", None)
            if isinstance(answered, str) and answered:
                self.answered_by.append(answered)


__all__ = ["RecordingClient"]
