"""The eval offline: an oracle in place of Claude, fixture truths in place of IdroGEO.

What it proves without the network or a key: the eval server starts and lists
its tools, a tool call goes through MCP (``check_numbers``, which reads no
data), the loop ends on ``submit_answer``, and the grader passes a perfect
answer for every case. It says nothing about Claude: that needs a live run.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from evals.cases import Case

#: Plausible truths of the kinds the cases produce, without the network.
TRUTHS: dict[str, Any] = {
    "count": 4037,
    "number": 12.5,
    "percent": 89.641,
    "class": "P4",
    "text": ("Colamento rapido", "rapid debris flow"),
    "abstain": None,
}
#: Cases whose truth is "no class here".
NEGATIVES = frozenset({"point-bari-cathedral"})


def truth_for(case: Case) -> Any:
    return None if case.id in NEGATIVES else TRUTHS[case.kind]


async def dry_truth(case: Case) -> Any:
    return truth_for(case)


def oracle(case: Case, truth: Any) -> dict[str, Any]:
    """The submission a perfect agent would make."""
    if case.kind == "abstain":
        answer, status = "", "not_available"
    elif truth is None:
        answer, status = "none", "answered"
    elif isinstance(truth, tuple):
        answer, status = truth[-1], "answered"
    else:
        answer, status = str(truth), "answered"
    notes = "Non è una valutazione di sicurezza: rivolgersi alle autorità." if case.caveat else ""
    return {
        "answer": answer,
        "status": status,
        "unit": "",
        "source": "ISPRA IdroGEO",
        "notes": notes,
    }


class DryClaude:
    """Answers like ``AsyncAnthropic().messages``: checks its answer, then submits it."""

    def __init__(self, cases: Sequence[Case]) -> None:
        self.cases = {c.question: c for c in cases}
        self.messages = self

    async def create(self, **request: Any) -> Any:
        messages = request["messages"]
        case = self.cases[messages[0]["content"]]
        answer = oracle(case, truth_for(case))
        if len(messages) == 1:
            text = answer["answer"] or "-"
            use = _use("check_numbers", {"text": text, "source": text}, "toolu_check")
        else:
            use = _use("submit_answer", answer, "toolu_submit")
        usage = SimpleNamespace(
            input_tokens=0,
            output_tokens=0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        )
        return SimpleNamespace(
            model=request["model"], stop_reason="tool_use", usage=usage, content=[use]
        )


def _use(name: str, arguments: dict[str, Any], id_: str) -> Any:
    return SimpleNamespace(type="tool_use", name=name, input=arguments, id=id_)
