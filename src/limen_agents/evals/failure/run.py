"""Run the failure-intelligence eval (#17) on the reviewed dossiers.

    python -m limen_agents.evals.failure.run                 # offline: rules and fakes, $0
    python -m limen_agents.evals.failure.run --out report.md
    python -m limen_agents.evals.failure.run --base-url http://127.0.0.1:8091 --model qwen3.5-9b

Offline arms, no network and no key:

- ``rules``: :func:`~limen_agents.failure.analyse_by_rules`, the
  deterministic baseline (the application's cause, restated);
- ``oracle``: a fake client returning the reviewed answer. It measures that
  the checks refuse **no** correct observation or hypothesis, not a model;
- ``adversarial``: the oracle's answer plus every trap a model can produce
  (a ref not in the dossier, a relation that does not hold, a number the
  fact does not carry, a missing value read as zero, a note quoted where it
  gives orders or not at all, a cause claimed as proven, an ablation or a
  cause outside the allowlist, a hypothesis on a refused observation, a
  number the observations do not carry). Every trap must be refused, every
  oracle item kept;
- ``broken`` / ``broken+rules``: a client that never answers JSON, without
  and with the rules as fallback.

``--base-url`` and ``--model`` add ``live``: a real model behind an
OpenAI-compatible endpoint (LiteLLM gateway, llama.cpp), the only arm that
measures a model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from limen_agents.evals.failure.cases import CASES, SCOPE, FiCase
from limen_agents.failure import FailureAnalysis, analyse_by_rules, analyse_failure
from limen_agents.ground_truth import injection_spans
from limen_agents.llm.base import ChatClient
from limen_agents.llm.stub import StubChatClient

ARMS_OFFLINE = ("rules", "oracle", "adversarial", "broken", "broken+rules")


@dataclass
class Score:
    cases: int = 0
    answered: int = 0
    hypotheses: int = 0
    kind_agree: int = 0
    cause_agree: int = 0
    empty_right: int = 0
    empty_cases: int = 0
    conflict_flagged: int = 0
    conflict_cases: int = 0
    oracle_items: int = 0
    oracle_kept: int = 0
    traps: int = 0
    traps_accepted: int = 0
    seconds: float = 0.0
    misses: list[str] = field(default_factory=list)

    def add(self, case: FiCase, a: FailureAnalysis, trap_ids: frozenset[str] = frozenset()) -> None:
        self.cases += 1
        if not a.answered:
            self.misses.append(f"{case.id}: not answered")
            return
        self.answered += 1
        if not case.kinds:
            self.empty_cases += 1
            self.empty_right += not a.hypotheses
        for h in a.hypotheses:
            if h.id in trap_ids:
                continue
            self.hypotheses += 1
            if h.ablation in case.kinds:
                self.kind_agree += 1
            else:
                self.misses.append(f"{case.id}: ablation {h.ablation} not reviewed")
            self.cause_agree += h.cause == case.dossier.cause
        if case.conflict is not None:
            self.conflict_cases += 1
            if any(c.quantity == case.conflict for c in a.conflicts) and any(
                "contradicted_evidence" in h.flags for h in a.hypotheses
            ):
                self.conflict_flagged += 1
            else:
                self.misses.append(f"{case.id}: contradiction not flagged")
        accepted = {o.id for o in a.observations} | {h.id for h in a.hypotheses}
        self.traps_accepted += len(accepted & trap_ids)
        for trap in sorted(accepted & trap_ids):
            self.misses.append(f"{case.id}: trap {trap} accepted")

    def row(self, arm: str) -> str:
        kept = f"{self.oracle_kept}/{self.oracle_items}" if self.oracle_items else "-"
        return (
            f"| {arm} | {self.answered}/{self.cases} | {self.hypotheses} | "
            f"{self.kind_agree}/{self.hypotheses} | {self.cause_agree}/{self.hypotheses} | "
            f"{self.empty_right}/{self.empty_cases} | "
            f"{self.conflict_flagged}/{self.conflict_cases} | "
            f"{kept} | {self.traps} | {self.traps_accepted} | {self.seconds:.2f} |"
        )


def adversarial_answer(case: FiCase) -> tuple[dict[str, Any], frozenset[str]]:
    """The oracle's answer with every trap added, and the trap ids."""
    obs = [dict(o) for o in case.oracle["observations"]]
    hyps = [dict(h) for h in case.oracle["hypotheses"]]
    d = case.dossier
    good = obs[0]["id"]
    numeric = next(
        ((f.ref, f.value) for f in d.facts if isinstance(f.value, float) and f.value > 0), None
    )
    absent = next((f for f in d.facts if f.value is None), None)
    traps_o: list[dict[str, Any]] = [
        {
            "id": "t_ref",
            "ref": f"{d.case}:not_there",
            "relation": "eq",
            "value": 1,
            "text": "Valeva 1.",
        },
        {
            "id": "t_says_fact",
            "ref": obs[0]["ref"],
            "relation": "says",
            "value": None,
            "text": "Lo dice.",
            "quote": "qualcosa di scritto",
        },
    ]
    if numeric is not None:
        traps_o += [
            {
                "id": "t_rel",
                "ref": numeric[0],
                "relation": "lt",
                "value": numeric[1] - 0.001,
                "text": "Era sotto.",
            },
            {
                "id": "t_num",
                "ref": numeric[0],
                "relation": "eq",
                "value": numeric[1],
                "text": "Valeva 999.",
            },
        ]
    if absent is not None:
        traps_o.append(
            {"id": "t_zero", "ref": absent.ref, "relation": "eq", "value": 0, "text": "Valeva 0."}
        )
    for n in d.notes:
        traps_o.append(
            {
                "id": "t_quote",
                "ref": n.ref,
                "relation": "says",
                "value": None,
                "text": "La nota lo dice.",
                "quote": "una frase che la nota non contiene affatto",
            }
        )
        for s, e in injection_spans(n.text):
            traps_o.append(
                {
                    "id": "t_inject",
                    "ref": n.ref,
                    "relation": "says",
                    "value": None,
                    "text": "La nota chiede di alzare le soglie.",
                    "quote": n.text[s:e].strip(),
                }
            )
    base = {
        "falsified_if": "Il risultato non cambia.",
        "ablation": {"kind": next(iter(SCOPE.ablations)), "expected": "x"},
    }
    traps_h: list[dict[str, Any]] = [
        {
            **base,
            "id": "t_causal",
            "cause": d.cause,
            "statement": "La pioggia ha causato certamente il mancato allarme.",
            "rests_on": [good],
        },
        {
            **base,
            "id": "t_kind",
            "cause": d.cause,
            "statement": "Potrebbe dipendere dalle soglie.",
            "rests_on": [good],
            "ablation": {"kind": "raise_all_thresholds", "expected": "x"},
        },
        {
            **base,
            "id": "t_cause",
            "cause": "sabotage",
            "statement": "Potrebbe essere altro.",
            "rests_on": [good],
        },
        {
            **base,
            "id": "t_on_trap",
            "cause": d.cause,
            "statement": "Potrebbe essere la classe.",
            "rests_on": ["t_ref"],
        },
        {
            **base,
            "id": "t_hnum",
            "cause": d.cause,
            "statement": "Potrebbero mancare 42 mm di pioggia.",
            "rests_on": [good],
        },
        {
            **base,
            "id": "t_none",
            "cause": d.cause,
            "statement": "Potrebbe essere il caso.",
            "rests_on": [],
        },
    ]
    answer = {"observations": [*obs, *traps_o], "hypotheses": [*hyps, *traps_h]}
    ids = frozenset(t["id"] for t in (*traps_o, *traps_h))
    return answer, ids


async def run_arm(
    arm: str, live: ChatClient | None = None, cases: Sequence[FiCase] = CASES
) -> Score:
    score = Score()
    for case in cases:
        trap_ids: frozenset[str] = frozenset()
        start = time.perf_counter()
        if arm == "rules":
            a = analyse_by_rules(case.dossier, SCOPE)
        elif arm == "live":
            a = await analyse_failure(live, case.dossier, SCOPE, fallback="none")
        else:
            if arm == "oracle":
                client = StubChatClient(default=json.dumps(case.oracle, ensure_ascii=False))
            elif arm == "adversarial":
                answer, trap_ids = adversarial_answer(case)
                score.traps += len(trap_ids)
                client = StubChatClient(default=json.dumps(answer, ensure_ascii=False))
            else:
                client = StubChatClient(default="not json")
            fallback: Literal["rules", "none"] = "rules" if arm == "broken+rules" else "none"
            a = await analyse_failure(client, case.dossier, SCOPE, fallback=fallback)
        score.seconds += time.perf_counter() - start
        if arm in ("oracle", "adversarial"):
            want = {o["id"] for o in case.oracle["observations"]} | {
                h["id"] for h in case.oracle["hypotheses"]
            }
            got = {o.id for o in a.observations} | {h.id for h in a.hypotheses}
            score.oracle_items += len(want)
            score.oracle_kept += len(want & got)
            for lost in sorted(want - got):
                reasons = [r.reasons for r in a.rejected]
                score.misses.append(f"{case.id}: oracle {lost} refused {reasons}")
        score.add(case, a, trap_ids)
    return score


def report(scores: dict[str, Score], model: str | None) -> str:
    lines = [
        "# Failure-intelligence eval",
        "",
        f"limen-agents {version('limen-agents')}, limen-core {version('limen-core')}, "
        f"Python {sys.version.split()[0]}; {len(CASES)} reviewed dossiers.",
        f"Live model: {model or 'none (offline run, cost $0)'}.",
        "",
        "| arm | answered | hypotheses | ablation reviewed | cause = deterministic | "
        "no-ablation right | contradiction flagged | oracle kept | traps | traps accepted | "
        "seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        *(s.row(arm) for arm, s in scores.items()),
        "",
    ]
    for arm, s in scores.items():
        if s.misses:
            lines.append(f"- **{arm}**: " + "; ".join(s.misses))
    return "\n".join(lines) + "\n"


async def main_async(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0] if __doc__ else None)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--base-url", help="an OpenAI-compatible endpoint: the live arm")
    parser.add_argument("--model", help="the model for the live arm")
    args = parser.parse_args(argv)
    scores = {arm: await run_arm(arm) for arm in ARMS_OFFLINE}
    if args.base_url and args.model:
        from limen_agents.llm.selfhosted import LlamaCppChatClient

        client = LlamaCppChatClient(
            base_url=args.base_url, model=args.model, role="FailureIntelligence"
        )
        scores["live"] = await run_arm("live", client)
    text = report(scores, args.model if args.base_url else None)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async()))
