"""Vendor-agnostic chat-client Protocols.

The intent is *minimal*: every executor + agent code path only depends
on :class:`ChatClient`. Provider SDKs (Anthropic, OpenAI, …) live behind
concrete factories that lazily import their dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One chat turn — the same DTO whatever the backing provider."""

    role: Role
    content: str


class LlmFactoryError(RuntimeError):
    """Raised when a factory can't be constructed (missing SDK, missing creds)."""


@runtime_checkable
class ChatClient(Protocol):
    """A thin async chat-completion abstraction.

    Implementations must:

    * Be **deterministic given the same inputs and a temperature of 0**
      (best-effort — vendors may drift; we don't depend on it).
    * Return raw text. JSON / Pydantic schemas live one layer up in the
      ChatAgent's response-validation logic.
    """

    @property
    def model(self) -> str:
        """The concrete model id this client targets."""
        ...

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: Literal["text", "json_object"] = "text",
    ) -> str:
        """Return the assistant message content for ``messages``."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool the model may call: its name, what it does, its arguments as a JSON Schema."""

    name: str
    description: str
    parameters: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A call the model asked for.

    ``error`` is set when the provider gave arguments that are not a JSON
    object: the call is answered with that error, never run.
    """

    id: str
    name: str
    arguments: Mapping[str, Any]
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ToolResult:
    """The answer to one :class:`ToolCall`: text for the model, or an error."""

    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class ToolResults:
    """The answers to all the calls of one :class:`ToolTurn`, sent back together."""

    results: tuple[ToolResult, ...]


@dataclass(frozen=True, slots=True)
class ToolTurn:
    """One answer of the model when it may call tools.

    ``stop_reason`` is the provider's own (``end_turn``, ``tool_use``,
    ``max_tokens``, ``stop``, ``tool_calls``, ``length``, …). ``raw`` is the
    provider's assistant message, sent back as it is in the next request: a
    Claude answer carries thinking blocks that must not be rebuilt.
    """

    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str = ""
    raw: Any = field(default=None, repr=False, compare=False)


#: A turn of a conversation with tools.
ToolMessage = ChatMessage | ToolTurn | ToolResults


@runtime_checkable
class ToolChatClient(Protocol):
    """A :class:`ChatClient` whose provider can call tools (Anthropic, OpenAI, Azure).

    Optional and separate: an implementation of :class:`ChatClient` alone stays
    one, and agents check ``isinstance(client, ToolChatClient)`` before using
    it. The self-hosted engines and the stub do not implement it.
    """

    @property
    def model(self) -> str:
        """The concrete model id this client targets."""
        ...

    async def chat_with_tools(
        self,
        messages: Sequence[ToolMessage],
        tools: Sequence[ToolSpec],
        *,
        max_tokens: int | None = None,
        tool_choice: Literal["auto", "none"] = "auto",
        response_format: Literal["text", "json_object"] = "text",
    ) -> ToolTurn:
        """One model call: its text and the tools it asks for.

        ``tool_choice="none"`` asks for the final answer: the tools stay
        declared (the history holds calls to them) but none may be called.
        Checks the budget before the call and records the tokens after it.
        """
        ...


@runtime_checkable
class LlmClientFactory(Protocol):
    """Builds a :class:`ChatClient` for a given agent role."""

    @property
    def provider(self) -> str:
        """A short label for the provider (``"anthropic"``, ``"openai"``…)."""
        ...

    def create(self, agent_role: str) -> ChatClient:
        """Construct the client for ``agent_role`` (``"RiskAnalyst"`` etc.)."""
        ...
