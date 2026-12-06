"""Which provider to use, from a plain :class:`LlmConfig`.

The order, when ``provider`` is not given:

1. an Anthropic key, if the SDK is installed;
2. an OpenAI key, if the SDK is installed;
3. a Foundry endpoint and key;
4. llama.cpp, the self-hosted server: the fallback with no credentials.

A cloud key whose SDK is missing does not crash: the self-hosted engine is the
intended one where the SDKs are not installed. ``provider`` set explicitly
wins, and fails loudly when its credentials are missing.

``local_only`` (#15) never selects a cloud provider, whatever keys are set:
autodetection goes straight to llama.cpp, and an explicit cloud provider, an
Ollama Cloud key or a gateway model routed to a paid API raises
:class:`LocalOnlyError`. There is no silent fallback to a cloud.

:func:`choose` makes the decision and :func:`build` constructs the library's
factory. An application with its own factories keeps the decision and replaces
the construction: ``resolve(config, builders={...})``. It can also take the
events (``on_event``) to log them its own way, and catch
:class:`MissingCredentialsError` to word the error for its operators.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable, Mapping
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

#: Builds the factory of one provider from the configuration.
Builder = Callable[["LlmConfig"], LlmClientFactory]

#: Receives each decision of :func:`choose`: ``(event, provider)``, the events
#: being ``llm.resolver.explicit``, ``llm.resolver.autodetect``,
#: ``llm.resolver.sdk_missing``, ``llm.resolver.fallback`` and
#: ``llm.resolver.local_only``.
OnEvent = Callable[[str, "Provider"], None]


class MissingCredentialsError(LlmFactoryError):
    """``provider`` was set explicitly but its credentials are not.

    ``provider`` and ``missing`` (what is not set, in plain words) let an
    application reword the error, for instance with its environment variables.
    """

    def __init__(self, provider: Provider, missing: str) -> None:
        super().__init__(f"provider {provider} but no {missing}")
        self.provider: Provider = provider
        self.missing = missing


class LocalOnlyError(LlmFactoryError):
    """``local_only`` is set but the configuration would reach a cloud."""


_MISSING: dict[str, str] = {
    "anthropic": "Anthropic API key",
    "openai": "OpenAI API key",
    "foundry": "Foundry endpoint and key pair",
}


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
    #: Never reach a cloud provider, not even when its keys are set.
    local_only: bool = False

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


def _log(event: str, provider: Provider) -> None:
    level = logging.WARNING if event == "llm.resolver.sdk_missing" else logging.INFO
    log.log(level, event, extra={"provider": provider})


def choose(
    config: LlmConfig,
    *,
    sdk_available: Callable[[str], bool] | None = None,
    on_event: OnEvent | None = None,
) -> Provider:
    """The provider the configuration selects, in the order of the module docstring.

    ``sdk_available`` replaces the import probe (the module's
    :func:`sdk_available` by default); ``on_event`` receives each decision
    instead of this module's logger. An explicit provider without its
    credentials raises :class:`MissingCredentialsError`.
    """
    # The parameter shadows the module's function: read it at call time, so a
    # test that patches the module's ``sdk_available`` still takes effect.
    probe = sdk_available if sdk_available is not None else globals()["sdk_available"]
    emit = on_event if on_event is not None else _log
    if config.local_only:
        return _choose_local(config, emit)
    explicit = config.provider
    if explicit is not None:
        emit("llm.resolver.explicit", explicit)
        present = {
            "anthropic": config.has_anthropic,
            "openai": config.has_openai,
            "foundry": config.has_foundry,
        }
        if not present.get(explicit, True):
            raise MissingCredentialsError(explicit, _MISSING[explicit])
        return explicit
    cloud: tuple[tuple[Provider, bool], ...] = (
        ("anthropic", config.has_anthropic),
        ("openai", config.has_openai),
    )
    for provider, present_key in cloud:
        if present_key:
            if probe(provider):
                emit("llm.resolver.autodetect", provider)
                return provider
            emit("llm.resolver.sdk_missing", provider)
    if config.has_foundry:
        emit("llm.resolver.autodetect", "foundry")
        return "foundry"
    emit("llm.resolver.fallback", "llamacpp")
    return "llamacpp"


_CLOUD: frozenset[str] = frozenset({"anthropic", "openai", "foundry"})


def _choose_local(config: LlmConfig, emit: OnEvent) -> Provider:
    provider: Provider = config.provider or "llamacpp"
    if provider in _CLOUD:
        raise LocalOnlyError(f"local_only but provider {provider} is a cloud")
    if provider == "ollama" and config.ollama_api_key is not None:
        raise LocalOnlyError("local_only but an Ollama key is set: that is Ollama Cloud")
    if provider == "llamacpp":
        models = {config.llamacpp_model, *config.declared_role_models.values()}
        paid = sorted(models & config.paid_gateway_models)
        if paid:
            raise LocalOnlyError(f"local_only but the gateway routes {paid} to a paid API")
    emit("llm.resolver.local_only", provider)
    return provider


def resolve(
    config: LlmConfig,
    *,
    budget: Budget = NO_BUDGET,
    post: Post = post_with_retry,
    budgets: Mapping[str, Budget] | None = None,
    builders: Mapping[Provider, Builder] | None = None,
    sdk_available: Callable[[str], bool] | None = None,
    on_event: OnEvent | None = None,
) -> LlmClientFactory:
    """The factory the configuration selects, in the order of the module docstring.

    A provider named in ``builders`` is built by that function, which gets the
    configuration and nothing else (``budget``, ``post`` and ``budgets`` are
    for the library's own factories); the others by :func:`build`.
    ``sdk_available`` and ``on_event`` go to :func:`choose`.
    """
    provider = choose(config, sdk_available=sdk_available, on_event=on_event)
    if builders is not None and provider in builders:
        return builders[provider](config)
    return build(config, provider, budget=budget, post=post, budgets=budgets)


__all__ = [
    "Builder",
    "LlmConfig",
    "LocalOnlyError",
    "MissingCredentialsError",
    "OnEvent",
    "Provider",
    "build",
    "choose",
    "resolve",
    "sdk_available",
]
