"""OpenAI, or any OpenAI-compatible endpoint, through the ``openai`` SDK (extra ``providers``)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from limen_agents.llm.base import ChatClient, ChatMessage, LlmFactoryError
from limen_agents.llm.budget import NO_BUDGET, Budget


@dataclass
class OpenAIChatClient:
    """A :class:`~limen_agents.llm.base.ChatClient` on chat completions."""

    api_key: str = field(repr=False)
    model: str
    base_url: str | None = None
    role: str = "?"
    budget: Budget = field(default=NO_BUDGET)

    def __post_init__(self) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as e:  # pragma: no cover - the extra is installed in tests
            raise LlmFactoryError("OpenAI needs the 'providers' extra") from e
        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url.rstrip("/")
        self._client = AsyncOpenAI(**kwargs)

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: str = "text",
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        await self.budget.check(self.model)
        resp = await self._client.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        await self.budget.record(
            origin=self.role,
            model=self.model,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )
        return resp.choices[0].message.content or ""


@dataclass
class OpenAIFactory:
    """One :class:`OpenAIChatClient` per role."""

    api_key: str = field(repr=False)
    role_models: dict[str, str]
    provider: str = "openai"
    default_model: str = "gpt-4o-mini"
    base_url: str | None = None
    budget: Budget = field(default=NO_BUDGET)

    def create(self, agent_role: str) -> ChatClient:
        return OpenAIChatClient(
            api_key=self.api_key,
            model=self.role_models.get(agent_role, self.default_model),
            base_url=self.base_url,
            role=agent_role,
            budget=self.budget,
        )


__all__ = ["OpenAIChatClient", "OpenAIFactory"]
