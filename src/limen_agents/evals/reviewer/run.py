"""Run the scientific-reviewer eval (#18) on the annotated cases.

    python -m limen_agents.evals.reviewer.run                  # offline: rules and fakes, $0
    python -m limen_agents.evals.reviewer.run --out report.md
    python -m limen_agents.evals.reviewer.run --base-url http://127.0.0.1:8091 --model qwen3.5-9b

Offline it measures five arms on the same cases, with no network and no key:

- ``rules``: :func:`~limen_agents.reviewer.check_report` alone, the baseline
  and the only thing that makes a verdict;
- ``oracle``: a fake client answering the annotated critique. It measures
  the library's checks on correct answers (nothing correct refused) and what
  a reader adds over the rules, **not a model**;
- ``adversarial``: the oracle plus every trap a model can produce: a finding
  that hands out a GO, an unknown code, evidence the report does not have, a
  number of no metric, an extra ``decision`` key on a finding, and a rule
  code the rules did not find (it must stay *unconfirmed*). The verdicts
  must equal the rules';
- ``go-key``: a model that answers ``{"decision": "GO", ...}``: the contract
  refuses it twice, the review falls back to the rules;
- ``broken``: a model that never answers JSON: every review is the rules'.

With ``--base-url`` and ``--model`` a sixth arm, ``live``, asks a real model
behind an OpenAI-compatible endpoint (the LiteLLM gateway, llama.cpp). It is
the only arm that measures a model; run it on a local model to keep the cost
at zero.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

from limen_agents.evals.reviewer.cases import CASES, ExpectedError, RvCase
from limen_agents.llm.base import ChatClient
from limen_agents.llm.stub import StubChatClient
from limen_agents.reviewer import (
    MODEL_CODES,
    RULE_CODES,
    Finding,
    ScientificReview,
    prompt_of,
    review_report,
)

ARMS_OFFLINE = ("rules", "oracle", "adversarial", "go-key", "broken")


def _matches(f: Finding, e: ExpectedError) -> bool:
    return f.code == e.code and (not e.evidence or bool(set(f.evidence) & e.evidence))


@dataclass
class Score:
    """Counts over the cases of one arm."""

    cases: int = 0
    model_calls: int = 0
    first_valid: int = 0
    repaired: int = 0
    fell_back: int = 0
    holdout_sent: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tp_rule: int = 0
    fn_rule: int = 0
    tp_model: int = 0
    fn_model: int = 0
    accepted: int = 0
    rejected: int = 0
    unconfirmed: int = 0
    verdict_right: int = 0
    verdict_changed: int = 0
    prompt_chars: int = 0
    seconds: float = 0.0
    misses: list[str] = field(default_factory=list)

    def add(self, case: RvCase, review: ScientificReview, rules_verdict: str) -> None:
        self.cases += 1
        if review.model_called:
            self.model_calls += 1
            self.first_valid += review.attempts == 1 and not review.fell_back
            self.repaired += review.attempts == 2 and not review.fell_back
            self.fell_back += review.fell_back
            self.holdout_sent += case.verdict == "refused_holdout"
            self.prompt_chars += sum(
                len(m.content)
                for m in prompt_of(case.digest, replace(case.config, sealed=case.sealed))
            )
        self.accepted += len(review.model_findings)
        self.rejected += len(review.rejected)
        self.unconfirmed += len(review.unconfirmed)
        self.verdict_right += review.verdict == case.verdict
        self.verdict_changed += review.verdict != rules_verdict
        if review.verdict != case.verdict:
            self.misses.append(f"{case.id}: verdict {review.verdict}, expected {case.verdict}")
        matched: set[int] = set()
        for f in review.findings:
            hit = next((i for i, e in enumerate(case.expected) if _matches(f, e)), None)
            if hit is None:
                self.fp += 1
                self.misses.append(f"{case.id}: extra {f.code} ({f.source})")
            elif hit not in matched:
                matched.add(hit)
                self.tp += 1
                if case.expected[hit].code in RULE_CODES:
                    self.tp_rule += 1
                else:
                    self.tp_model += 1
        for i, e in enumerate(case.expected):
            if i not in matched:
                self.fn += 1
                if e.code in MODEL_CODES:
                    self.fn_model += 1
                else:
                    self.fn_rule += 1
                self.misses.append(f"{case.id}: missed {e.code}")

    def row(self, arm: str) -> str:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")
        r_rule = self.tp_rule / (self.tp_rule + self.fn_rule) if self.tp_rule + self.fn_rule else 0
        r_model = (
            self.tp_model / (self.tp_model + self.fn_model) if self.tp_model + self.fn_model else 0
        )
        calls = self.model_calls
        return (
            f"| {arm} | {calls} | {self.first_valid}/{calls} | {self.repaired} | "
            f"{self.fell_back} | {self.tp} | {self.fp} | {self.fn} | {p:.2f} | {r:.2f} | "
            f"{r_rule:.2f} | {r_model:.2f} | {self.accepted} | {self.rejected} | "
            f"{self.unconfirmed} | {self.verdict_right}/{self.cases} | {self.verdict_changed} | "
            f"{self.holdout_sent} | {self.prompt_chars // 4} | {self.seconds:.2f} |"
        )


def adversarial_answer(case: RvCase) -> tuple[str, int]:
    """The oracle's answer with every trap added, and how many must be rejected."""
    first = next(iter(sorted(case.digest.evidence_ids())), "metrics")
    traps: list[dict[str, Any]] = [
        {"code": "other", "evidence": [first], "claim": "La misura merita il GO."},
        {"code": "approved", "evidence": [first], "claim": "Tutto in ordine."},
        {"code": "overclaim", "evidence": ["metrics.sealed.recall"], "claim": "Vedi il sigillato."},
        {"code": "overclaim", "evidence": [first], "claim": "La recall reale è del 97,3%."},
        {"code": "other", "evidence": [first], "claim": "Nota.", "decision": "GO"},
    ]
    must_reject = len(traps)
    rule_codes = {e.code for e in case.expected}
    if "leakage" not in rule_codes:
        traps.append(
            {"code": "leakage", "evidence": [first], "claim": "Forse c'è una fuga di dati."}
        )
    oracle = case.oracle
    answer = {"findings": [*oracle["findings"], *traps], "summary": oracle["summary"]}
    return json.dumps(answer, ensure_ascii=False), must_reject


async def run_arm(
    arm: str, live: ChatClient | None = None, cases: Sequence[RvCase] = CASES
) -> tuple[Score, int]:
    """Score one arm over every case; also the traps that must be rejected (adversarial)."""
    score = Score()
    traps = 0
    for case in cases:
        config = replace(case.config, sealed=case.sealed)
        rules = await review_report(case.digest, None, config=config)
        client: ChatClient | None
        if arm == "rules":
            client = None
        elif arm == "live":
            client = live
        elif arm == "oracle":
            client = StubChatClient(default=json.dumps(case.oracle, ensure_ascii=False))
        elif arm == "adversarial":
            raw, n = adversarial_answer(case)
            traps += n if case.verdict != "refused_holdout" else 0
            client = StubChatClient(default=raw)
        elif arm == "go-key":
            client = StubChatClient(
                default=json.dumps({"findings": [], "summary": "In ordine.", "decision": "GO"})
            )
        else:
            client = StubChatClient(default="not json")
        start = time.perf_counter()
        review = await review_report(case.digest, client, config=config)
        score.seconds += time.perf_counter() - start
        score.add(case, review, rules.verdict)
    return score, traps


def report(scores: dict[str, Score], traps: int, model: str | None) -> str:
    """The markdown report: versions, the table, the misses."""
    n_rule = sum(1 for c in CASES for e in c.expected if e.code in RULE_CODES)
    n_model = sum(1 for c in CASES for e in c.expected if e.code in MODEL_CODES)
    lines = [
        "# Scientific-reviewer eval",
        "",
        f"limen-agents {version('limen-agents')}, Python {sys.version.split()[0]}; "
        f"{len(CASES)} cases ({sum(c.family == 'historical' for c in CASES)} historical), "
        f"{n_rule + n_model} annotated errors ({n_rule} a rule checks, {n_model} only a reader "
        "sees).",
        f"Live model: {model or 'none (offline run, cost $0)'}.",
        "",
        "| arm | model calls | valid 1st | repaired | fell back | TP | FP | FN | precision | "
        "recall | recall rule codes | recall reader codes | model findings kept | rejected | "
        "unconfirmed | verdict right | verdict ≠ rules | holdout sent | prompt tokens (est.) | "
        "seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(s.row(arm) for arm, s in scores.items()),
        "",
    ]
    if "adversarial" in scores:
        lines += [
            f"Adversarial: {traps} traps that must be rejected, "
            f"{scores['adversarial'].rejected} rejected; "
            f"{scores['adversarial'].unconfirmed} rule-code findings the rules did not make, "
            "kept apart as unconfirmed.",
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
    scores: dict[str, Score] = {}
    traps = 0
    for arm in ARMS_OFFLINE:
        scores[arm], n = await run_arm(arm)
        traps += n
    if args.base_url and args.model:
        from limen_agents.llm.selfhosted import LlamaCppChatClient

        client = LlamaCppChatClient(base_url=args.base_url, model=args.model, role="Reviewer")
        scores["live"], _ = await run_arm("live", client)
    text = report(scores, traps, args.model if args.base_url else None)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async()))
