"""LLM providers behind one small Protocol, with a spending cap.

:class:`ChatClient` is the only thing an agent depends on. :func:`choose` picks
the provider from a :class:`LlmConfig` (Anthropic, OpenAI, Microsoft Foundry,
Ollama or llama.cpp) and :func:`resolve` builds it, with the application's
factories when it gives them. A :class:`~limen_agents.llm.budget.Budget` caps the paid ones.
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
from limen_agents.llm.resolver import (
    LlmConfig,
    MissingCredentialsError,
    Provider,
    build,
    choose,
    resolve,
)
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
    "MissingCredentialsError",
    "MonthlyBudget",
    "NoBudget",
    "Provider",
    "Role",
    "SpendStore",
    "StubChatClient",
    "StubLlmClientFactory",
    "build",
    "choose",
    "resolve",
]
