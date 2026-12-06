"""What a pretrained model can really do here, before an agent relies on it (#15).

Three pieces, none of which trains, fine-tunes or downloads anything:

- :class:`ModelCandidate` and :func:`check_candidate`: a configurable catalogue of
  pretrained models (Hugging Face or an equivalent registry, run by vLLM,
  llama.cpp or Ollama). Each candidate is pinned: revision, weights format,
  quantisation, licence of the weights, memory, runtime. A candidate is refused
  when it is not pinned, needs remote code, or does not fit the host.
- :func:`probe`: an opt-in, read-only probe of a model behind an
  OpenAI-compatible endpoint (the LiteLLM gateway). It sends synthetic prompts
  only, no data, and measures whether JSON mode and tool calling work,
  with latency and tokens. A failure is recorded, never raised.
- :func:`json_with_repair`: one call, one repair if the answer does not
  parse, then the caller's deterministic fallback.

The local gateway does not get tool calling from this module: a model whose
probe passes ``tools_ok`` is a candidate for it. The self-hosted client stays
JSON-only until such a model is tested on the development suite.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from limen_agents.llm.base import ChatClient, ChatMessage
from limen_agents.llm.http import Post, post_with_retry

Runtime = Literal["llamacpp", "vllm", "ollama"]
WeightsFormat = Literal["gguf", "safetensors"]

#: Revisions that move: a candidate pinned to one of these is not pinned.
_MOVING = frozenset({"", "main", "master", "latest", "head"})


# --------------------------------------------------------------------------- catalogue


@dataclass(frozen=True, slots=True)
class ModelCandidate:
    """One pretrained model as the catalogue declares it; nothing here is verified yet."""

    id: str
    source: str
    revision: str
    runtime: Runtime
    weights_format: WeightsFormat
    license: str
    ram_gb: float
    quantization: str | None = None
    weights_sha256: str | None = None
    context_tokens: int | None = None
    trust_remote_code: bool = False

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ModelCandidate:
        """A candidate from a catalogue entry (YAML or JSON); unknown keys are refused."""
        known = set(cls.__dataclass_fields__)
        extra = sorted(set(data) - known)
        if extra:
            raise ValueError(f"unknown keys in candidate {data.get('id')!r}: {extra}")
        return cls(**dict(data))


def check_candidate(
    candidate: ModelCandidate,
    *,
    ram_gb: float,
    licenses: frozenset[str],
) -> tuple[str, ...]:
    """Why the candidate cannot be downloaded on this host; empty when it can.

    Not pinned (a moving revision), remote code, a weights format other than
    GGUF or safetensors, a licence not in ``licenses``, or more memory than
    ``ram_gb``. Passing says the candidate may be fetched and probed, not
    that it is good.
    """
    reasons: list[str] = []
    if candidate.revision.strip().lower() in _MOVING:
        reasons.append(f"revision {candidate.revision!r} is not pinned")
    if candidate.trust_remote_code:
        reasons.append("needs remote code")
    if candidate.weights_format not in ("gguf", "safetensors"):
        reasons.append(f"weights format {candidate.weights_format!r}")
    if candidate.license not in licenses:
        reasons.append(f"licence {candidate.license!r} not accepted")
    if not candidate.ram_gb > 0:
        reasons.append("memory not declared")
    elif candidate.ram_gb > ram_gb:
        reasons.append(f"needs {candidate.ram_gb} GB, the host has {ram_gb}")
    return tuple(reasons)


# --------------------------------------------------------------------------- probe


@dataclass(frozen=True, slots=True)
class Capabilities:
    """What one probe of a model measured.

    ``None`` is "not measured" (the step failed before saying), never "no".
    ``effective_model`` is the model that answered: a gateway may serve
    another one on fallback.
    """

    model: str
    effective_model: str | None = None
    json_valid: bool | None = None
    json_correct: bool | None = None
    tools_ok: bool | None = None
    latency_s: Mapping[str, float] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    invalid_outputs: int = 0
    errors: tuple[str, ...] = ()


_JSON_PROMPT = (
    'Reply with a JSON object and nothing else: {"answer": <the sum of 2 and 2 as a number>}'
)
_TOOL = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}


async def probe(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 60.0,
    tools: bool = True,
    post: Post = post_with_retry,
    clock: Callable[[], float] = time.monotonic,
) -> Capabilities:
    """Ask ``model`` two synthetic questions; record what worked, how fast, at what cost.

    Opt-in and read-only: the prompts carry no data, and nothing is written.
    The JSON step asks for ``{"answer": 4}`` in JSON mode; the tool step
    declares one tool and checks the model calls it with JSON arguments. An
    HTTP error, a timeout or a malformed body is an entry of ``errors``.
    Point it at the gateway, never at a private backend.
    """
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    state: dict[str, Any] = {"latency": {}, "pt": 0, "ct": 0, "invalid": 0, "errors": []}
    effective: str | None = None

    async def ask(step: str, body: dict[str, Any]) -> Mapping[str, Any] | None:
        nonlocal effective
        start = clock()
        try:
            resp = await post(url, body, headers, timeout_s)
        except Exception as exc:  # a probe records, it does not raise
            state["errors"].append(f"{step}: {type(exc).__name__}: {exc}")
            return None
        state["latency"][step] = round(clock() - start, 3)
        if resp.status_code >= 400:
            state["errors"].append(f"{step}: HTTP {resp.status_code}")
            return None
        try:
            data = resp.json()
            message = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            state["invalid"] += 1
            state["errors"].append(f"{step}: malformed response")
            return None
        usage = data.get("usage") or {}
        state["pt"] += int(usage.get("prompt_tokens") or 0)
        state["ct"] += int(usage.get("completion_tokens") or 0)
        effective = resp.headers.get("x-litellm-model-name") or data.get("model") or effective
        return message if isinstance(message, Mapping) else None

    base = {"model": model, "temperature": 0.0, "stream": False, "max_tokens": 64}
    json_valid: bool | None = None
    json_correct: bool | None = None
    message = await ask(
        "json",
        {
            **base,
            "messages": [{"role": "user", "content": _JSON_PROMPT}],
            "response_format": {"type": "json_object"},
        },
    )
    if message is not None:
        try:
            value = json.loads(str(message.get("content") or ""))
            json_valid = isinstance(value, dict)
            json_correct = json_valid and value.get("answer") == 4
        except json.JSONDecodeError:
            json_valid, json_correct = False, False
        if not json_valid:
            state["invalid"] += 1

    tools_ok: bool | None = None
    if tools:
        message = await ask(
            "tools",
            {
                **base,
                "messages": [{"role": "user", "content": "Use the tool to add 2 and 3."}],
                "tools": [_TOOL],
                "tool_choice": "auto",
            },
        )
        if message is not None:
            tools_ok = _called_add(message.get("tool_calls"))
            if not tools_ok:
                state["invalid"] += 1

    return Capabilities(
        model=model,
        effective_model=None if effective is None else str(effective),
        json_valid=json_valid,
        json_correct=json_correct,
        tools_ok=tools_ok,
        latency_s=dict(state["latency"]),
        prompt_tokens=state["pt"],
        completion_tokens=state["ct"],
        invalid_outputs=state["invalid"],
        errors=tuple(state["errors"]),
    )


def _called_add(calls: Any) -> bool:
    if not isinstance(calls, list) or not calls:
        return False
    try:
        function = calls[0]["function"]
        arguments = json.loads(function.get("arguments") or "")
    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError):
        return False
    return function.get("name") == "add" and isinstance(arguments, dict)


# --------------------------------------------------------------------------- JSON with one repair


@dataclass(frozen=True, slots=True)
class JsonOutcome[T]:
    """The parsed value, and how it was reached: first answer, repair or fallback."""

    value: T
    attempts: int
    repaired: bool = False
    fell_back: bool = False
    errors: tuple[str, ...] = ()


async def json_with_repair[T](
    client: ChatClient,
    messages: Sequence[ChatMessage],
    parse: Callable[[str], T],
    *,
    fallback: Callable[[], T],
    max_tokens: int | None = None,
) -> JsonOutcome[T]:
    """Ask in JSON mode; on a parse error ask once more with the error; then fall back.

    ``parse`` raises on anything it does not accept (``json.JSONDecodeError``,
    a pydantic ``ValidationError``, ``ValueError``). A client error (timeout,
    budget, HTTP) goes straight to ``fallback``: the fallback is
    deterministic, never a second model.
    """
    errors: list[str] = []
    history = list(messages)
    calls = 0
    for attempt in (1, 2):
        calls = attempt
        try:
            raw = await client.chat(
                history, temperature=0.0, max_tokens=max_tokens, response_format="json_object"
            )
        except Exception as exc:  # any failure of the call ends in the fallback
            errors.append(f"call {attempt}: {type(exc).__name__}: {exc}")
            break
        try:
            return JsonOutcome(parse(raw), attempt, repaired=attempt == 2, errors=tuple(errors))
        except Exception as exc:  # parse decides what it refuses
            errors.append(f"parse {attempt}: {type(exc).__name__}: {str(exc)[:200]}")
            history = [
                *messages,
                ChatMessage("assistant", raw),
                ChatMessage(
                    "user",
                    "That answer is not valid: "
                    f"{str(exc)[:300]}. Reply again with the JSON object only.",
                ),
            ]
    return JsonOutcome(fallback(), calls, fell_back=True, errors=tuple(errors))


__all__ = [
    "Capabilities",
    "JsonOutcome",
    "ModelCandidate",
    "Runtime",
    "WeightsFormat",
    "check_candidate",
    "json_with_repair",
    "probe",
]
