"""Which provider to use, from a plain :class:`LlmConfig`.

The order, when ``provider`` is not given:

1. an Anthropic key, if the SDK is installed;
2. an OpenAI key, if the SDK is installed;
3. a Foundry endpoint and key;
4. llama.cpp, the self-hosted server: the fallback with no credentials.

A cloud key whose SDK is missing does not crash: the self-hosted engine is the
intended one where the SDKs are not installed. ``provider`` set explicitly
wins, and fails loudly when its credentials are missing.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from limen_agents.llm.anthropic import AnthropicFactory
from limen_agents.llm.base import LlmClientFactory, LlmFactoryError
from limen_agents.llm.budget import NO_BUDGET, Budget
from limen_agents.llm.foundry import FoundryFactory
from limen_agents.llm.http import Post, post_with_retry
from limen_agents.llm.openai import OpenAIFactory
from limen_agents.llm.selfhosted import (
    LLAMACPP_TIMEOUT_S,
    OLLAMA_TIMEOUT_S,
    LlamaCppFactory,
    OllamaFactory,
)

log = logging.getLogger(__name__)

Provider = Literal["anthropic", "openai", "foundry", "ollama", "llamacpp"]


@dataclass(frozen=True)
class LlmConfig:
    """Everything the resolver needs, with no settings framework behind it.

    ``role_models`` maps a role (``"RiskAnalyst"``) to a model id for the cloud
    providers. ``declared_role_models`` is the part of it the operator really
    set: the self-hosted engines use only that, because default Claude ids
    mean nothing to a local gateway, and every other role falls back to the
    engine's ``*_model``.
    """

    provider: Provider | None = None
    role_models: Mapping[str, str] = field(default_factory=dict)
    declared_role_models: Mapping[str, str] = field(default_factory=dict)
    anthropic_api_key: str | None = field(default=None, repr=False)
    openai_api_key: str | None = field(default=None, repr=False)
    azure_endpoint: str | None = None
    azure_api_key: str | None = field(default=None, repr=False)
    foundry_anthropic_endpoint: str | None = None
    foundry_anthropic_api_key: str | None = field(default=None, repr=False)
    ollama_base_url: str = "http://localhost:11434"
    ollama_api_key: str | None = field(default=None, repr=False)
    ollama_model: str = "qwen3.6:latest"
    ollama_timeout_s: float = OLLAMA_TIMEOUT_S
    llamacpp_base_url: str = "http://localhost:8080"
    llamacpp_api_key: str | None = field(default=None, repr=False)
    llamacpp_model: str = "qwen3.5-9b"
    llamacpp_timeout_s: float = LLAMACPP_TIMEOUT_S
    llamacpp_role_timeouts: Mapping[str, float] = field(default_factory=dict)
    #: Gateway model names routed to a paid API: checked against the budget.
    paid_gateway_models: frozenset[str] = frozenset()

    @property
    def has_anthropic(self) -> bool:
        return self.anthropic_api_key is not None

    @property
    def has_openai(self) -> bool:
        return self.openai_api_key is not None

    @property
    def has_foundry(self) -> bool:
        azure = self.azure_endpoint is not None and self.azure_api_key is not None
        claude = (
            self.foundry_anthropic_endpoint is not None
            and self.foundry_anthropic_api_key is not None
        )
        return azure or claude


def sdk_available(module: str) -> bool:
    """Whether ``module`` can be imported."""
    return importlib.util.find_spec(module) is not None


def build(
    config: LlmConfig,
    provider: Provider,
    *,
    budget: Budget = NO_BUDGET,
    post: Post = post_with_retry,
    budgets: Mapping[str, Budget] | None = None,
) -> LlmClientFactory:
    """The factory of ``provider``, without checking credentials.

    ``budgets`` gives a provider its own budget; a provider it does not
    name gets ``budget``. Pass ``budgets={"openai": NO_BUDGET}`` to cap
    only the others.
    """
    if budgets is not None and provider in budgets:
        budget = budgets[provider]
    if provider == "anthropic":
        assert config.anthropic_api_key is not None
        return AnthropicFactory(
            api_key=config.anthropic_api_key, role_models=dict(config.role_models), budget=budget
        )
    if provider == "openai":
        assert config.openai_api_key is not None
        return OpenAIFactory(
            api_key=config.openai_api_key, role_models=dict(config.role_models), budget=budget
        )
    if provider == "foundry":
        return FoundryFactory(
            role_models=dict(config.role_models),
            azure_endpoint=config.azure_endpoint,
            azure_api_key=config.azure_api_key,
            anthropic_endpoint=config.foundry_anthropic_endpoint,
            anthropic_api_key=config.foundry_anthropic_api_key,
            budget=budget,
        )
    if provider == "ollama":
        return OllamaFactory(
            base_url=config.ollama_base_url,
            role_models=dict(config.declared_role_models),
            default_model=config.ollama_model,
            api_key=config.ollama_api_key,
            timeout_s=config.ollama_timeout_s,
            post=post,
        )
    return LlamaCppFactory(
        base_url=config.llamacpp_base_url,
        role_models=dict(config.declared_role_models),
        default_model=config.llamacpp_model,
        api_key=config.llamacpp_api_key,
        timeout_s=config.llamacpp_timeout_s,
        role_timeouts=dict(config.llamacpp_role_timeouts),
        budget=budget,
        paid_models=config.paid_gateway_models,
        post=post,
    )


def resolve(
    config: LlmConfig,
    *,
    budget: Budget = NO_BUDGET,
    post: Post = post_with_retry,
    budgets: Mapping[str, Budget] | None = None,
) -> LlmClientFactory:
    """The factory the configuration selects, in the order of the module docstring."""
    explicit = config.provider
    if explicit is not None:
        log.info("llm.resolver.explicit", extra={"provider": explicit})
        if explicit == "anthropic" and not config.has_anthropic:
            raise LlmFactoryError("provider anthropic but no Anthropic API key")
        if explicit == "openai" and not config.has_openai:
            raise LlmFactoryError("provider openai but no OpenAI API key")
        if explicit == "foundry" and not config.has_foundry:
            raise LlmFactoryError("provider foundry but no Foundry endpoint and key pair")
        return build(config, explicit, budget=budget, post=post, budgets=budgets)
    if config.has_anthropic:
        if sdk_available("anthropic"):
            return build(config, "anthropic", budget=budget, budgets=budgets)
        log.warning("llm.resolver.sdk_missing", extra={"provider": "anthropic"})
    if config.has_openai:
        if sdk_available("openai"):
            return build(config, "openai", budget=budget, budgets=budgets)
        log.warning("llm.resolver.sdk_missing", extra={"provider": "openai"})
    if config.has_foundry:
        return build(config, "foundry", budget=budget, budgets=budgets)
    log.info("llm.resolver.fallback", extra={"provider": "llamacpp"})
    return build(config, "llamacpp", budget=budget, post=post, budgets=budgets)


__all__ = ["LlmConfig", "Provider", "build", "resolve", "sdk_available"]
