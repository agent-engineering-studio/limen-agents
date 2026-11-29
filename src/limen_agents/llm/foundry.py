"""Microsoft Foundry: Claude or Azure OpenAI, whichever has an endpoint and a key.

With both, Claude wins, as in the global order of :mod:`limen_agents.llm.resolver`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from limen_agents.llm.anthropic import AnthropicChatClient
from limen_agents.llm.base import ChatClient, LlmFactoryError
from limen_agents.llm.budget import NO_BUDGET, Budget
from limen_agents.llm.openai import OpenAIChatClient

#: Claude on Foundry keeps the cap Limen has always given it there.
FOUNDRY_CLAUDE_MAX_TOKENS = 1024


@dataclass
class FoundryFactory:
    role_models: dict[str, str]
    provider: str = "foundry"
    azure_endpoint: str | None = None
    azure_api_key: str | None = field(default=None, repr=False)
    anthropic_endpoint: str | None = None
    anthropic_api_key: str | None = field(default=None, repr=False)
    default_model: str = "gpt-4o-mini"
    budget: Budget = field(default=NO_BUDGET)

    def create(self, agent_role: str) -> ChatClient:
        model = self.role_models.get(agent_role, self.default_model)
        if self.anthropic_endpoint and self.anthropic_api_key:
            return AnthropicChatClient(
                api_key=self.anthropic_api_key,
                model=model,
                role=agent_role,
                budget=self.budget,
                base_url=self.anthropic_endpoint,
                max_tokens=FOUNDRY_CLAUDE_MAX_TOKENS,
                effort=None,
            )
        if self.azure_endpoint and self.azure_api_key:
            return OpenAIChatClient(
                api_key=self.azure_api_key,
                model=model,
                base_url=self.azure_endpoint,
                role=agent_role,
            )
        raise LlmFactoryError("FoundryFactory has no endpoint and key pair")


__all__ = ["FOUNDRY_CLAUDE_MAX_TOKENS", "FoundryFactory"]
