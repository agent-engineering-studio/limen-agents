"""LLM providers behind one small Protocol, with a spending cap.

:class:`ChatClient` is the only thing an agent depends on. :func:`choose` picks
the provider from a :class:`LlmConfig` (Anthropic, OpenAI, Microsoft Foundry,
Ollama or llama.cpp) and :func:`resolve` builds it, with the application's
factories when it gives them. A :class:`~limen_agents.llm.budget.Budget` caps the paid ones.

:class:`ToolChatClient` is the optional part for the providers that call tools
(Anthropic, OpenAI, Azure OpenAI, Claude on Foundry); :func:`run_tool_loop`
lets such a client call read-only tools within :class:`ToolLoopLimits`.
"""

from limen_agents.llm.base import (
    ChatClient,
    ChatMessage,
    LlmClientFactory,
    LlmFactoryError,
    Role,
    ToolCall,
    ToolChatClient,
    ToolMessage,
    ToolResult,
    ToolResults,
    ToolSpec,
    ToolTurn,
)
from limen_agents.llm.budget import (
    NO_BUDGET,
    Budget,
    BudgetExceededError,
    MonthlyBudget,
    NoBudget,
    SpendStore,
)
from limen_agents.llm.capabilities import (
    Capabilities,
    JsonOutcome,
    ModelCandidate,
    check_candidate,
    json_with_repair,
    probe,
)
from limen_agents.llm.resolver import (
    LlmConfig,
    LocalOnlyError,
    MissingCredentialsError,
    Provider,
    build,
    choose,
    resolve,
)
from limen_agents.llm.stub import StubChatClient, StubLlmClientFactory, StubToolChatClient
from limen_agents.llm.tool_loop import (
    LoopTool,
    ToolExecution,
    ToolLoopError,
    ToolLoopLimits,
    ToolLoopResult,
    ToolReply,
    run_tool_loop,
)

__all__ = [
    "NO_BUDGET",
    "Budget",
    "BudgetExceededError",
    "Capabilities",
    "ChatClient",
    "ChatMessage",
    "JsonOutcome",
    "LlmClientFactory",
    "LlmConfig",
    "LlmFactoryError",
    "LocalOnlyError",
    "LoopTool",
    "MissingCredentialsError",
    "ModelCandidate",
    "MonthlyBudget",
    "NoBudget",
    "Provider",
    "Role",
    "SpendStore",
    "StubChatClient",
    "StubLlmClientFactory",
    "StubToolChatClient",
    "ToolCall",
    "ToolChatClient",
    "ToolExecution",
    "ToolLoopError",
    "ToolLoopLimits",
    "ToolLoopResult",
    "ToolMessage",
    "ToolReply",
    "ToolResult",
    "ToolResults",
    "ToolSpec",
    "ToolTurn",
    "build",
    "check_candidate",
    "choose",
    "json_with_repair",
    "probe",
    "resolve",
    "run_tool_loop",
]
