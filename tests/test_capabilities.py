"""Local-only selection, the capability probe, the catalogue and JSON with one repair (#15)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import pytest

from limen_agents.llm import ChatMessage, LlmConfig, StubChatClient, choose, resolve
from limen_agents.llm.budget import BudgetExceededError
from limen_agents.llm.capabilities import (
    ModelCandidate,
    check_candidate,
    json_with_repair,
    probe,
)
from limen_agents.llm.resolver import LocalOnlyError
from limen_agents.llm.selfhosted import LlamaCppFactory, OllamaFactory

ALL_KEYS: dict[str, Any] = {
    "anthropic_api_key": "a",
    "openai_api_key": "o",
    "azure_endpoint": "https://az",
    "azure_api_key": "z",
}


# --------------------------------------------------------------------------- local only


def test_local_only_never_autodetects_a_cloud_even_with_every_key() -> None:
    events: list[tuple[str, str]] = []
    config = LlmConfig(local_only=True, **ALL_KEYS)
    assert (
        choose(config, sdk_available=lambda _m: True, on_event=lambda e, p: events.append((e, p)))
        == "llamacpp"
    )
    assert events == [("llm.resolver.local_only", "llamacpp")]
    factory = resolve(config, sdk_available=lambda _m: True)
    assert isinstance(factory, LlamaCppFactory)
    # without local_only the same keys pick Anthropic: the flag is what changes it
    assert choose(LlmConfig(**ALL_KEYS), sdk_available=lambda _m: True) == "anthropic"


@pytest.mark.parametrize("provider", ["anthropic", "openai", "foundry"])
def test_local_only_refuses_an_explicit_cloud(provider: str) -> None:
    with pytest.raises(LocalOnlyError, match="cloud"):
        choose(LlmConfig(local_only=True, provider=provider, **ALL_KEYS))  # type: ignore[arg-type]


def test_local_only_refuses_ollama_cloud_and_paid_gateway_routes() -> None:
    with pytest.raises(LocalOnlyError, match="Ollama Cloud"):
        choose(LlmConfig(local_only=True, provider="ollama", ollama_api_key="k"))
    assert isinstance(resolve(LlmConfig(local_only=True, provider="ollama")), OllamaFactory)
    paid = LlmConfig(
        local_only=True,
        declared_role_models={"Briefing": "fast-cloud"},
        paid_gateway_models=frozenset({"fast-cloud"}),
    )
    with pytest.raises(LocalOnlyError, match="fast-cloud"):
        choose(paid)
    fine = LlmConfig(local_only=True, paid_gateway_models=frozenset({"fast-cloud"}))
    assert choose(fine) == "llamacpp"


def test_local_only_needs_no_credentials() -> None:
    assert choose(LlmConfig(local_only=True)) == "llamacpp"


# --------------------------------------------------------------------------- catalogue

GOOD: dict[str, Any] = {
    "id": "qwen3.5-9b-q4",
    "source": "hf:Qwen/Qwen3.5-9B-Instruct-GGUF",
    "revision": "3f2a9c1",
    "runtime": "llamacpp",
    "weights_format": "gguf",
    "license": "apache-2.0",
    "ram_gb": 7.5,
    "quantization": "Q4_K_M",
    "context_tokens": 32768,
}
LICENSES = frozenset({"apache-2.0", "mit"})


def test_a_pinned_fitting_candidate_passes() -> None:
    c = ModelCandidate.from_mapping(GOOD)
    assert check_candidate(c, ram_gb=16, licenses=LICENSES) == ()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"revision": "main"}, "not pinned"),
        ({"trust_remote_code": True}, "remote code"),
        ({"weights_format": "pickle"}, "weights format"),
        ({"license": "llama-community"}, "licence"),
        ({"ram_gb": 40.0}, "needs 40.0 GB"),
        ({"ram_gb": 0.0}, "memory not declared"),
    ],
)
def test_a_candidate_is_refused_with_its_reason(change: dict[str, Any], reason: str) -> None:
    c = ModelCandidate.from_mapping({**GOOD, **change})
    reasons = check_candidate(c, ram_gb=16, licenses=LICENSES)
    assert any(reason in r for r in reasons)


def test_unknown_catalogue_keys_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        ModelCandidate.from_mapping({**GOOD, "lora": "x"})


# --------------------------------------------------------------------------- probe


def _gateway(
    json_content: str | None = '{"answer": 4}',
    tool_calls: Any = None,
    status: int = 200,
    raise_on: str | None = None,
) -> tuple[Any, list[Mapping[str, Any]]]:
    seen: list[Mapping[str, Any]] = []

    async def post(
        url: str, body: Mapping[str, Any], headers: Mapping[str, str] | None, timeout: float
    ) -> httpx.Response:
        seen.append(body)
        step = "tools" if "tools" in body else "json"
        if raise_on == step:
            raise httpx.ReadTimeout("slow")
        message: dict[str, Any] = {"content": json_content if step == "json" else ""}
        if step == "tools":
            message["tool_calls"] = tool_calls
        data = {
            "model": "served-model",
            "choices": [{"message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        return httpx.Response(status, json=data)

    return post, seen


ADD_CALL = [{"id": "1", "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'}}]


async def test_probe_measures_json_tools_latency_and_tokens() -> None:
    post, seen = _gateway(tool_calls=ADD_CALL)
    ticks = iter([0.0, 0.5, 1.0, 3.0])
    caps = await probe("http://gw/", "m", post=post, clock=lambda: next(ticks))
    assert (caps.json_valid, caps.json_correct, caps.tools_ok) == (True, True, True)
    assert caps.latency_s == {"json": 0.5, "tools": 2.0}
    assert (caps.prompt_tokens, caps.completion_tokens) == (20, 10)
    assert caps.effective_model == "served-model" and caps.errors == ()
    assert seen[0]["response_format"] == {"type": "json_object"}
    # synthetic prompts only: nothing but the two fixed questions leaves
    assert [b["messages"][0]["content"] for b in seen][1] == "Use the tool to add 2 and 3."


async def test_probe_records_malformed_json_and_ignored_tools() -> None:
    post, _ = _gateway(json_content="four", tool_calls=None)
    caps = await probe("http://gw", "m", post=post)
    assert (caps.json_valid, caps.json_correct, caps.tools_ok) == (False, False, False)
    assert caps.invalid_outputs == 2
    post, _ = _gateway(
        json_content='{"answer": 5}',
        tool_calls=[{"function": {"name": "add", "arguments": "nope"}}],
    )
    caps = await probe("http://gw", "m", post=post)
    assert (caps.json_valid, caps.json_correct, caps.tools_ok) == (True, False, False)


async def test_probe_never_raises_on_timeouts_or_http_errors() -> None:
    post, _ = _gateway(raise_on="tools")
    caps = await probe("http://gw", "m", post=post)
    assert caps.json_valid is True and caps.tools_ok is None
    assert caps.errors and "ReadTimeout" in caps.errors[0]
    post, _ = _gateway(status=503)
    caps = await probe("http://gw", "m", post=post, tools=False)
    assert caps.json_valid is None and caps.errors == ("json: HTTP 503",)

    async def broken(*_a: Any) -> httpx.Response:
        return httpx.Response(200, text="<html>")

    caps = await probe("http://gw", "m", post=broken, tools=False)
    assert caps.invalid_outputs == 1 and caps.errors == ("json: malformed response",)


# --------------------------------------------------------------------------- JSON with one repair

ASK = [ChatMessage("user", "give me json")]


def _parse(raw: str) -> int:
    value = json.loads(raw)
    if not isinstance(value, dict) or "n" not in value:
        raise ValueError("missing n")
    return int(value["n"])


async def test_json_first_answer() -> None:
    client = StubChatClient(canned_responses=['{"n": 3}'])
    out = await json_with_repair(client, ASK, _parse, fallback=lambda: -1)
    assert (out.value, out.attempts, out.repaired, out.fell_back) == (3, 1, False, False)


async def test_json_one_repair_carries_the_error() -> None:
    client = StubChatClient(canned_responses=["not json", '{"n": 4}'])
    out = await json_with_repair(client, ASK, _parse, fallback=lambda: -1)
    assert (out.value, out.attempts, out.repaired) == (4, 2, True)
    repair: Sequence[ChatMessage] = client.calls[1]
    assert repair[1] == ChatMessage("assistant", "not json")
    assert "not valid" in repair[2].content


async def test_json_falls_back_after_one_repair_only() -> None:
    client = StubChatClient(canned_responses=["x", '{"m": 1}', '{"n": 9}'])
    out = await json_with_repair(client, ASK, _parse, fallback=lambda: -1)
    assert (out.value, out.attempts, out.fell_back) == (-1, 2, True)
    assert len(client.calls) == 2 and len(out.errors) == 2


class _Failing:
    model = "m"

    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0

    async def chat(self, *_a: Any, **_k: Any) -> str:
        self.calls += 1
        raise self.exc


@pytest.mark.parametrize(
    "exc", [BudgetExceededError("cap"), httpx.ReadTimeout("slow"), RuntimeError("HTTP 500")]
)
async def test_json_a_failed_call_goes_straight_to_the_fallback(exc: Exception) -> None:
    client = _Failing(exc)
    out = await json_with_repair(client, ASK, _parse, fallback=lambda: -1)
    assert (out.value, out.fell_back, client.calls) == (-1, True, 1)
