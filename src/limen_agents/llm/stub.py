"""A chat client that never reaches the network, for tests and for running without a model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from limen_agents.llm.base import ChatClient, ChatMessage


@dataclass
class StubChatClient:
    """Returns canned responses in order, then ``default``; ``calls`` records every request."""

    model: str = "stub-model-v1"
    canned_responses: list[str] = field(default_factory=list)
    default: str = "{}"
    calls: list[Sequence[ChatMessage]] = field(default_factory=list)

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: str = "text",
    ) -> str:
        self.calls.append(tuple(messages))
        if self.canned_responses:
            return self.canned_responses.pop(0)
        return self.default


@dataclass
class StubLlmClientFactory:
    """One :class:`StubChatClient` per role, built once."""

    provider: str = "stub"
    canned_by_role: Mapping[str, list[str]] = field(default_factory=dict)
    default_by_role: Mapping[str, str] = field(default_factory=dict)
    _clients: dict[str, StubChatClient] = field(default_factory=dict)

    def create(self, agent_role: str) -> ChatClient:
        if agent_role not in self._clients:
            self._clients[agent_role] = StubChatClient(
                model=f"stub-{agent_role.lower()}",
                canned_responses=list(self.canned_by_role.get(agent_role, [])),
                default=self.default_by_role.get(agent_role, "{}"),
            )
        return self._clients[agent_role]


__all__ = ["StubChatClient", "StubLlmClientFactory"]
