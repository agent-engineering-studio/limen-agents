"""Self-hosted engines with an OpenAI-compatible endpoint: llama.cpp (llama-swap, a
LiteLLM gateway) and Ollama, host or cloud. Plain HTTP, no SDK.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from limen_agents.llm.base import ChatClient, ChatMessage
from limen_agents.llm.budget import NO_BUDGET, Budget
from limen_agents.llm.http import Post, post_with_retry

log = logging.getLogger(__name__)

#: The ceiling of a llama.cpp request: swap, prompt and generation. Too low cuts
#: a healthy model; too high makes a broken engine look like a slow one. A role
#: pointed at a slow model gets its own ceiling (``role_timeouts``).
LLAMACPP_TIMEOUT_S = 120.0
#: Local models writing a full briefing take minutes.
OLLAMA_TIMEOUT_S = 300.0


def payload(
    model: str,
    messages: Sequence[ChatMessage],
    *,
    temperature: float,
    max_tokens: int | None,
    response_format: str,
) -> dict[str, Any]:
    """The body of an OpenAI-compatible chat completion."""
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
        "temperature": temperature,
        "stream": False,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if response_format == "json_object":
        # llama.cpp constrains sampling with a JSON grammar: well formed by
        # construction, not by the model's good behaviour.
        body["response_format"] = {"type": "json_object"}
    return body


@dataclass
class LlamaCppChatClient:
    """llama.cpp, or a gateway in front of it that may route some models to paid APIs."""

    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = LLAMACPP_TIMEOUT_S
    role: str = "?"
    budget: Budget = field(default=NO_BUDGET)
    #: The model names that the gateway sends to a paid API: those are checked
    #: against the budget before the call.
    paid_models: frozenset[str] = frozenset()
    post: Post = post_with_retry

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: str = "text",
    ) -> str:
        url = f"{self.base_url.rstrip('/')}/v1/chat/completions"
        if self.model in self.paid_models:
            await self.budget.check(self.model)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        resp = await self.post(
            url,
            payload(
                self.model,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            ),
            headers,
            self.timeout_s,
        )
        # A non-retryable 4xx comes back as a response: a wrong base_url (a 404
        # from another service on the port) must say so, not fail on parsing.
        if resp.status_code >= 400:
            raise RuntimeError(
                f"llama.cpp endpoint returned HTTP {resp.status_code} for {url} "
                f"(model={self.model!r}): {resp.text[:200]}"
            )
        data = resp.json()
        usage = data.get("usage") or {}
        # The model that answered, not the one asked: a gateway fallback may
        # have served another one, and the spend goes to who generated.
        answered = resp.headers.get("x-litellm-model-name") or str(data.get("model") or "")
        answered = answered.rsplit("/", 1)[-1] or self.model
        log.info(
            "llm.usage",
            extra={
                "model": self.model,
                "effective_model": answered,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
            },
        )
        await self.budget.record(
            origin=self.role,
            model=answered,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        )
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected llama.cpp response shape: {exc}") from exc


@dataclass
class LlamaCppFactory:
    base_url: str
    role_models: dict[str, str]
    provider: str = "llamacpp"
    default_model: str = "qwen3.5-9b"
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = LLAMACPP_TIMEOUT_S
    role_timeouts: dict[str, float] = field(default_factory=dict)
    budget: Budget = field(default=NO_BUDGET)
    paid_models: frozenset[str] = frozenset()
    post: Post = post_with_retry

    def create(self, agent_role: str) -> ChatClient:
        return LlamaCppChatClient(
            base_url=self.base_url,
            model=self.role_models.get(agent_role, self.default_model),
            api_key=self.api_key,
            timeout_s=self.role_timeouts.get(agent_role, self.timeout_s),
            role=agent_role,
            budget=self.budget,
            paid_models=self.paid_models,
            post=self.post,
        )


@dataclass
class OllamaChatClient:
    """Ollama on a host (no key) or Ollama Cloud (a bearer key)."""

    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = OLLAMA_TIMEOUT_S
    post: Post = post_with_retry

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: str = "text",
    ) -> str:
        url = f"{self.base_url.rstrip('/')}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        resp = await self.post(
            url,
            payload(
                self.model,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            ),
            headers,
            self.timeout_s,
        )
        data = resp.json()
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected Ollama response shape: {exc}") from exc


@dataclass
class OllamaFactory:
    base_url: str
    role_models: dict[str, str]
    provider: str = "ollama"
    default_model: str = "qwen2.5:32b"
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = OLLAMA_TIMEOUT_S
    post: Post = post_with_retry

    def create(self, agent_role: str) -> ChatClient:
        return OllamaChatClient(
            base_url=self.base_url,
            model=self.role_models.get(agent_role, self.default_model),
            api_key=self.api_key,
            timeout_s=self.timeout_s,
            post=self.post,
        )


__all__ = [
    "LLAMACPP_TIMEOUT_S",
    "OLLAMA_TIMEOUT_S",
    "LlamaCppChatClient",
    "LlamaCppFactory",
    "OllamaChatClient",
    "OllamaFactory",
    "payload",
]
