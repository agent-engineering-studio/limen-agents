"""Providers, resolver and budget, with no network."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from limen_agents.llm import (
    NO_BUDGET,
    BudgetExceededError,
    ChatMessage,
    LlmConfig,
    LlmFactoryError,
    MissingCredentialsError,
    MonthlyBudget,
    StubLlmClientFactory,
    build,
    choose,
    resolve,
)
from limen_agents.llm.anthropic import AnthropicChatClient, AnthropicFactory, system_and_body
from limen_agents.llm.budget import first_of_next_month
from limen_agents.llm.foundry import FoundryFactory
from limen_agents.llm.http import post_with_retry
from limen_agents.llm.openai import OpenAIChatClient, OpenAIFactory
from limen_agents.llm.selfhosted import LlamaCppFactory, OllamaFactory, payload

MESSAGES = [ChatMessage("system", "be brief"), ChatMessage("user", "hi")]


class Spend:
    def __init__(self, spent: str = "0") -> None:
        self.spent = Decimal(spent)
        self.rows: list[dict[str, Any]] = []
        self.fail = False

    async def month_spend(self) -> Decimal:
        if self.fail:
            raise RuntimeError("db down")
        return self.spent

    async def record(self, **row: Any) -> None:
        if self.fail:
            raise RuntimeError("db down")
        self.rows.append(row)


def _cost(model: str, i: int, o: int, batch: bool) -> Decimal | None:
    return None if model == "local" else Decimal(i + o) / 1000


async def test_monthly_budget_checks_records_and_caches() -> None:
    store = Spend("4.5")
    now = [0.0]
    budget = MonthlyBudget(store, limit_usd=Decimal(5), cost=_cost, clock=lambda: now[0])
    await budget.check("claude")
    assert await budget.record(
        origin="r", model="claude", input_tokens=400, output_tokens=200
    ) == Decimal("0.6")
    assert store.rows[0]["cost_usd"] == Decimal("0.6")
    # The cached spend grew with the call: the next check refuses.
    with pytest.raises(BudgetExceededError, match="monthly cap"):
        await budget.check("claude")
    assert await budget.record(origin="r", model="local", input_tokens=9, output_tokens=9) == 0
    assert await budget.exceeded()


async def test_a_budget_that_cannot_be_read_is_closed_and_a_lost_record_keeps_the_cost() -> None:
    store = Spend()
    store.fail = True
    budget = MonthlyBudget(store, limit_usd=lambda: Decimal(1), cost=_cost)
    with pytest.raises(BudgetExceededError, match="cannot be read"):
        await budget.check("claude")
    assert await budget.record(origin="r", model="m", input_tokens=1000, output_tokens=0) == 1


def test_first_of_next_month() -> None:
    assert first_of_next_month(date(2026, 12, 9)) == date(2027, 1, 1)
    assert first_of_next_month(date(2026, 11, 29)) == date(2026, 12, 1)


async def test_no_budget_lets_everything_through() -> None:
    await NO_BUDGET.check("x")
    assert await NO_BUDGET.record(origin="", model="", input_tokens=1, output_tokens=1) == 0


def _post(
    status: int, body: dict[str, Any], seen: list[Any], headers: dict[str, str] | None = None
) -> Any:
    async def post(url: str, data: Any, hdrs: Any, timeout: float) -> httpx.Response:
        seen.append((url, data, hdrs, timeout))
        return httpx.Response(status, json=body, headers=headers or {})

    return post


ANSWER = {
    "choices": [{"message": {"content": "ok"}}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}


async def test_llamacpp_checks_paid_models_records_the_answering_model() -> None:
    seen: list[Any] = []
    store = Spend()
    budget = MonthlyBudget(store, limit_usd=Decimal(9), cost=_cost)
    factory = LlamaCppFactory(
        base_url="http://gw/",
        role_models={"Briefing": "fast-cloud"},
        api_key="k",
        role_timeouts={"Briefing": 9.0},
        budget=budget,
        paid_models=frozenset({"fast-cloud"}),
        post=_post(200, ANSWER, seen, {"x-litellm-model-name": "anthropic/claude"}),
    )
    client = factory.create("Briefing")
    assert await client.chat(MESSAGES, response_format="json_object", max_tokens=50) == "ok"
    url, body, hdrs, timeout = seen[0]
    assert url == "http://gw/v1/chat/completions" and timeout == 9.0
    assert hdrs == {"Authorization": "Bearer k"}
    assert body["response_format"] == {"type": "json_object"} and body["max_tokens"] == 50
    assert store.rows[0]["model"] == "claude" and store.rows[0]["origin"] == "Briefing"
    assert factory.create("Other").model == "qwen3.5-9b"  # type: ignore[attr-defined]


async def test_llamacpp_says_a_wrong_url_and_a_wrong_shape() -> None:
    bad = LlamaCppFactory(base_url="http://x", role_models={}, post=_post(404, {}, []))
    with pytest.raises(RuntimeError, match="HTTP 404"):
        await bad.create("r").chat(MESSAGES)
    odd = LlamaCppFactory(base_url="http://x", role_models={}, post=_post(200, {"x": 1}, []))
    with pytest.raises(RuntimeError, match="response shape"):
        await odd.create("r").chat(MESSAGES)


async def test_ollama() -> None:
    seen: list[Any] = []
    factory = OllamaFactory(
        base_url="http://o", role_models={}, api_key=None, post=_post(200, ANSWER, seen)
    )
    assert await factory.create("r").chat(MESSAGES) == "ok"
    assert seen[0][2] is None and seen[0][1]["model"] == "qwen2.5:32b"
    broken = OllamaFactory(base_url="http://o", role_models={}, post=_post(200, {}, []))
    with pytest.raises(RuntimeError, match="Ollama"):
        await broken.create("r").chat(MESSAGES)


def test_payload_and_system_split() -> None:
    assert "response_format" not in payload(
        "m", MESSAGES, temperature=0, max_tokens=None, response_format="text"
    )
    system, body = system_and_body([*MESSAGES, ChatMessage("assistant", "a")])
    assert system == "be brief"
    assert body == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a"}]


class _Messages:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def _claude(text: str, stop: str = "end_turn") -> Any:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", text=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


async def test_anthropic_client_sends_the_system_apart_and_records() -> None:
    store = Spend()
    client = AnthropicChatClient(
        api_key="k",
        model="claude",
        role="Briefing",
        budget=MonthlyBudget(store, limit_usd=Decimal(9), cost=_cost),
    )
    messages = _Messages(_claude("testo"))
    client._client = SimpleNamespace(messages=messages)  # type: ignore[attr-defined]
    assert await client.chat(MESSAGES) == "testo"
    assert messages.kwargs["system"] == "be brief" and messages.kwargs["output_config"] == {
        "effort": "low"
    }
    assert store.rows[0]["input_tokens"] == 10
    client._client = SimpleNamespace(messages=_Messages(_claude("", "max_tokens")))  # type: ignore[attr-defined]
    with pytest.raises(LlmFactoryError, match="no usable text"):
        await client.chat(MESSAGES)


async def test_openai_client() -> None:
    client = OpenAIChatClient(api_key="k", model="gpt", base_url="http://x/")
    completions = _Messages(
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="r"))], usage=None)
    )
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))  # type: ignore[attr-defined]
    assert await client.chat(MESSAGES, response_format="json_object", max_tokens=9) == "r"
    assert completions.kwargs["response_format"] == {"type": "json_object"}


def test_factories_pick_their_clients() -> None:
    assert AnthropicFactory(api_key="k", role_models={"A": "m"}).create("A").model == "m"
    assert OpenAIFactory(api_key="k", role_models={}).create("A").model == "gpt-4o-mini"
    claude = FoundryFactory(
        role_models={}, anthropic_endpoint="http://f", anthropic_api_key="k"
    ).create("A")
    assert (
        isinstance(claude, AnthropicChatClient)
        and claude.max_tokens == 1024
        and claude.effort is None
    )
    azure = FoundryFactory(role_models={}, azure_endpoint="http://a", azure_api_key="k").create("A")
    assert isinstance(azure, OpenAIChatClient)
    with pytest.raises(LlmFactoryError):
        FoundryFactory(role_models={}).create("A")


def test_resolver_order_and_explicit_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve(LlmConfig()).provider == "llamacpp"
    assert resolve(LlmConfig(anthropic_api_key="k", openai_api_key="o")).provider == "anthropic"
    assert resolve(LlmConfig(openai_api_key="o")).provider == "openai"
    assert resolve(LlmConfig(azure_endpoint="e", azure_api_key="k")).provider == "foundry"
    assert resolve(LlmConfig(provider="ollama")).provider == "ollama"
    for provider in ("anthropic", "openai", "foundry"):
        with pytest.raises(LlmFactoryError):
            resolve(LlmConfig(provider=provider))  # type: ignore[arg-type]
    monkeypatch.setattr("limen_agents.llm.resolver.sdk_available", lambda m: False)
    assert resolve(LlmConfig(anthropic_api_key="k", openai_api_key="o")).provider == "llamacpp"


def test_self_hosted_use_only_declared_roles() -> None:
    config = LlmConfig(role_models={"A": "claude-x"}, declared_role_models={"B": "fast"})
    llama = build(config, "llamacpp")
    assert llama.create("A").model == "qwen3.5-9b"  # type: ignore[attr-defined]
    assert llama.create("B").model == "fast"  # type: ignore[attr-defined]


async def test_stub_factory() -> None:
    factory = StubLlmClientFactory(canned_by_role={"A": ["one"]}, default_by_role={"A": "after"})
    client = factory.create("A")
    assert factory.create("A") is client
    assert [await client.chat(MESSAGES), await client.chat(MESSAGES)] == ["one", "after"]
    assert await factory.create("B").chat(MESSAGES) == "{}"


async def test_post_with_retry_retries_then_returns() -> None:
    answers = iter([httpx.Response(503), httpx.Response(200, json={"a": 1})])
    transport = httpx.MockTransport(lambda request: next(answers))
    resp = await post_with_retry("http://x", {"q": 1}, None, 5, backoff_s=0, transport=transport)
    assert json.loads(resp.text) == {"a": 1}

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(httpx.ConnectError):
        await post_with_retry(
            "http://x", {}, None, 5, backoff_s=0, transport=httpx.MockTransport(down)
        )


def test_no_repr_shows_an_api_key() -> None:
    from limen_agents.llm.anthropic import AnthropicChatClient, AnthropicFactory
    from limen_agents.llm.openai import OpenAIFactory
    from limen_agents.llm.resolver import LlmConfig
    from limen_agents.llm.selfhosted import LlamaCppFactory

    key = "sk-secret-value"
    shown = [
        AnthropicFactory(api_key=key, role_models={}),
        AnthropicChatClient(api_key=key, model="m", role="briefing"),
        OpenAIFactory(api_key=key, role_models={}),
        LlamaCppFactory(base_url="http://x", role_models={}, default_model="m", api_key=key),
        LlmConfig(anthropic_api_key=key, openai_api_key=key, llamacpp_api_key=key),
    ]
    for thing in shown:
        assert key not in repr(thing)


def test_a_provider_can_have_its_own_budget() -> None:
    from limen_agents.llm.anthropic import AnthropicFactory
    from limen_agents.llm.budget import NO_BUDGET
    from limen_agents.llm.openai import OpenAIFactory
    from limen_agents.llm.resolver import LlmConfig, build

    class Capped:
        async def check(self, model: str) -> None:
            return None

        async def record(self, **_: Any) -> None:
            return None

    capped = Capped()
    config = LlmConfig(anthropic_api_key="a", openai_api_key="o")
    uncapped = {"openai": NO_BUDGET}
    claude = build(config, "anthropic", budget=capped, budgets=uncapped)
    gpt = build(config, "openai", budget=capped, budgets=uncapped)
    assert isinstance(claude, AnthropicFactory) and claude.budget is capped
    assert isinstance(gpt, OpenAIFactory) and gpt.budget is NO_BUDGET


def test_choose_names_the_provider_without_building_it(monkeypatch: pytest.MonkeyPatch) -> None:
    assert choose(LlmConfig()) == "llamacpp"
    assert choose(LlmConfig(anthropic_api_key="k", openai_api_key="o")) == "anthropic"
    assert choose(LlmConfig(provider="ollama")) == "ollama"
    assert choose(LlmConfig(anthropic_api_key="k"), sdk_available=lambda m: False) == "llamacpp"
    monkeypatch.setattr("limen_agents.llm.resolver.sdk_available", lambda m: False)
    assert choose(LlmConfig(openai_api_key="o")) == "llamacpp"
    assert choose(LlmConfig(openai_api_key="o"), sdk_available=lambda m: True) == "openai"


def test_choose_reports_its_events() -> None:
    seen: list[tuple[str, str]] = []
    config = LlmConfig(anthropic_api_key="k", openai_api_key="o")
    choose(config, sdk_available=lambda m: m == "openai", on_event=lambda e, p: seen.append((e, p)))
    assert seen == [
        ("llm.resolver.sdk_missing", "anthropic"),
        ("llm.resolver.autodetect", "openai"),
    ]
    seen.clear()
    choose(LlmConfig(provider="llamacpp"), on_event=lambda e, p: seen.append((e, p)))
    assert seen == [("llm.resolver.explicit", "llamacpp")]
    seen.clear()
    choose(LlmConfig(), on_event=lambda e, p: seen.append((e, p)))
    assert seen == [("llm.resolver.fallback", "llamacpp")]


def test_missing_credentials_carry_the_provider() -> None:
    with pytest.raises(MissingCredentialsError) as caught:
        choose(LlmConfig(provider="foundry"))
    assert caught.value.provider == "foundry"
    assert caught.value.missing == "Foundry endpoint and key pair"
    assert str(caught.value) == "provider foundry but no Foundry endpoint and key pair"
    assert isinstance(caught.value, LlmFactoryError)


def test_builders_replace_the_construction_of_their_provider() -> None:
    mine = StubLlmClientFactory()
    builders = {"llamacpp": lambda config: mine}
    assert resolve(LlmConfig(), builders=builders) is mine  # type: ignore[arg-type]
    other = resolve(LlmConfig(provider="ollama"), builders=builders)  # type: ignore[arg-type]
    assert isinstance(other, OllamaFactory)
    received: list[LlmConfig] = []
    config = LlmConfig(openai_api_key="o")
    resolve(
        config,
        builders={"openai": lambda c: received.append(c) or mine},
        sdk_available=lambda m: True,
    )
    assert received == [config]
