"""Claude through the official ``anthropic`` SDK (extra ``providers``)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from limen_agents.llm.base import ChatClient, ChatMessage, LlmFactoryError
from limen_agents.llm.budget import NO_BUDGET, Budget

log = logging.getLogger(__name__)

#: Claude models from Haiku 5.5 on always think, and thinking spends
#: ``max_tokens`` before the text: at 1024 a briefing came back with no words
#: and 1024 tokens paid. The cap is wide; the cost is what the model writes.
DEFAULT_MAX_TOKENS = 16000
#: Narrative roles reword numbers already computed: they need little reasoning.
EFFORT = "low"


def system_and_body(messages: Sequence[ChatMessage]) -> tuple[str | None, list[dict[str, str]]]:
    """The system prompt apart, and the turns as the Messages API wants them."""
    system = [m.content for m in messages if m.role == "system"]
    body = [
        {"role": "user" if m.role == "user" else "assistant", "content": m.content}
        for m in messages
        if m.role != "system"
    ]
    return ("\n\n".join(system) if system else None), body


@dataclass
class AnthropicChatClient:
    """A :class:`~limen_agents.llm.base.ChatClient` on Claude."""

    api_key: str = field(repr=False)
    model: str
    role: str = "?"
    budget: Budget = field(default=NO_BUDGET)
    base_url: str | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    effort: str | None = EFFORT

    def __post_init__(self) -> None:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as e:  # pragma: no cover - the extra is installed in tests
            raise LlmFactoryError("Claude needs the 'providers' extra") from e
        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url.rstrip("/")
        self._client = AsyncAnthropic(**kwargs)

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        # Accepted for Protocol parity, never sent: the Messages API rejects
        # ``temperature`` on every current model.
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: str = "text",
    ) -> str:
        system, body = system_and_body(messages)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": body,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if system:
            kwargs["system"] = system
        await self.budget.check(self.model)
        response = await self._client.messages.create(**kwargs)
        await self.budget.record(
            origin=self.role,
            model=self.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        text = "".join(
            str(block.text) for block in response.content if getattr(block, "type", None) == "text"
        )
        # An empty or cut answer is not an answer: the caller treats it as a
        # model failure and writes its fallback, with the real reason.
        if response.stop_reason in {"max_tokens", "refusal"} or not text.strip():
            log.warning(
                "anthropic.unusable_answer",
                extra={"model": self.model, "role": self.role, "stop": response.stop_reason},
            )
            raise LlmFactoryError(
                f"{self.model}: no usable text (stop_reason={response.stop_reason})"
            )
        return text


@dataclass
class AnthropicFactory:
    """One :class:`AnthropicChatClient` per role, with the role's model."""

    api_key: str = field(repr=False)
    role_models: dict[str, str]
    provider: str = "anthropic"
    default_model: str = "claude-haiku-5-5"
    budget: Budget = field(default=NO_BUDGET)
    base_url: str | None = None

    def create(self, agent_role: str) -> ChatClient:
        return AnthropicChatClient(
            api_key=self.api_key,
            model=self.role_models.get(agent_role, self.default_model),
            role=agent_role,
            budget=self.budget,
            base_url=self.base_url,
        )


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "EFFORT",
    "AnthropicChatClient",
    "AnthropicFactory",
    "system_and_body",
]
