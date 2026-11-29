"""LLM providers behind one small Protocol, with a spending cap.

:class:`ChatClient` is the only thing an agent depends on. :func:`resolve` picks
the provider from a :class:`LlmConfig`: Anthropic, OpenAI, Microsoft Foundry,
Ollama or llama.cpp. A :class:`~limen_agents.llm.budget.Budget` caps the paid ones.
"""

from limen_agents.llm.base import ChatClient, ChatMessage, LlmClientFactory, LlmFactoryError, Role
from limen_agents.llm.budget import (
    NO_BUDGET,
    Budget,
    BudgetExceededError,
    MonthlyBudget,
    NoBudget,
    SpendStore,
)
from limen_agents.llm.resolver import LlmConfig, Provider, build, resolve
from limen_agents.llm.stub import StubChatClient, StubLlmClientFactory

__all__ = [
    "NO_BUDGET",
    "Budget",
    "BudgetExceededError",
    "ChatClient",
    "ChatMessage",
    "LlmClientFactory",
    "LlmConfig",
    "LlmFactoryError",
    "MonthlyBudget",
    "NoBudget",
    "Provider",
    "Role",
    "SpendStore",
    "StubChatClient",
    "StubLlmClientFactory",
    "build",
    "resolve",
]
