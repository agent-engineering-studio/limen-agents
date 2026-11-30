"""OpenAI, or any OpenAI-compatible endpoint, through the ``openai`` SDK (extra ``providers``)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from limen_agents.llm.base import (
    ChatClient,
    ChatMessage,
    LlmFactoryError,
    ToolCall,
    ToolMessage,
    ToolSpec,
    ToolTurn,
)
from limen_agents.llm.budget import NO_BUDGET, Budget


def tool_messages(messages: Sequence[ToolMessage]) -> list[dict[str, Any]]:
    """A conversation with tools as chat completions want it.

    An assistant turn carries its ``tool_calls``; each answer is a ``tool``
    message with the call's id. An error is said in the content, chat
    completions having no error flag.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, ChatMessage):
            out.append({"role": m.role, "content": m.content})
        elif isinstance(m, ToolTurn):
            turn: dict[str, Any] = {"role": "assistant", "content": m.text or None}
            if m.tool_calls:
                turn["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": json.dumps(dict(c.arguments), ensure_ascii=False),
                        },
                    }
                    for c in m.tool_calls
                ]
            out.append(turn)
        else:
            out += [
                {
                    "role": "tool",
                    "tool_call_id": r.call_id,
                    "content": f"ERROR: {r.content}" if r.is_error else r.content,
                }
                for r in m.results
            ]
    return out


def function_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    """The tools as chat completions declare them."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": dict(t.parameters),
            },
        }
        for t in tools
    ]


def _call(raw: Any) -> ToolCall:
    name = str(raw.function.name)
    try:
        arguments = json.loads(raw.function.arguments or "{}")
    except (json.JSONDecodeError, TypeError) as exc:
        return ToolCall(str(raw.id), name, {}, f"arguments are not valid JSON: {exc}")
    if not isinstance(arguments, dict):
        return ToolCall(str(raw.id), name, {}, "arguments are not an object")
    return ToolCall(str(raw.id), name, arguments)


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

    async def chat_with_tools(
        self,
        messages: Sequence[ToolMessage],
        tools: Sequence[ToolSpec],
        *,
        max_tokens: int | None = None,
        tool_choice: Literal["auto", "none"] = "auto",
        response_format: Literal["text", "json_object"] = "text",
    ) -> ToolTurn:
        """One chat completion with ``tools``; its ``tool_calls`` become :class:`ToolCall`."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": tool_messages(messages),
            "tools": function_tools(tools),
            "tool_choice": tool_choice,
            "temperature": 0.0,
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
        choice = resp.choices[0]
        message = choice.message
        return ToolTurn(
            text=message.content or "",
            tool_calls=tuple(_call(c) for c in (getattr(message, "tool_calls", None) or ())),
            stop_reason=str(getattr(choice, "finish_reason", "") or ""),
        )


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


__all__ = ["OpenAIChatClient", "OpenAIFactory", "function_tools", "tool_messages"]
