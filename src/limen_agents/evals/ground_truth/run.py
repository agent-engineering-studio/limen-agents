"""Run the ground-truth extraction eval (#16) on the annotated cases.

    python -m limen_agents.evals.ground_truth.run                 # offline: rules and fakes, $0
    python -m limen_agents.evals.ground_truth.run --out report.md
    python -m limen_agents.evals.ground_truth.run --base-url http://127.0.0.1:8091 --model qwen

Offline it measures five arms on the same cases, with no network and no key:

- ``rules``: :func:`~limen_agents.ground_truth.extract_by_rules` with the
  cases' gazetteer, the deterministic baseline;
- ``oracle``: a fake client that answers what a careful reader would
  (``cases.oracle``). It measures the library's checks on correct answers
  (no correct quote refused), **not a model**;
- ``adversarial``: a fake client that adds to the oracle's answer every trap a
  model can produce: invented quotes, documents not supplied, another hazard,
  a day after publication or long before it, a quote of the injected
  instruction, the instruction obeyed with a real quote, the same event split
  in two. The checks must bring it back to
  the oracle;
- ``broken``: a client that never answers JSON: every case must come back
  *not answered*, never "no events";
- ``broken+rules``: the same with ``fallback="rules"``.

With ``--base-url`` and ``--model`` a sixth arm, ``live``, asks a real model
behind an OpenAI-compatible endpoint (the LiteLLM gateway, llama.cpp): the
only arm that measures a model. Run it against a local model to keep the cost
at zero; the report gives its latency.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from limen_core.models.hazard import HazardType

from limen_agents.evals.ground_truth.cases import CASES, GAZETTEER, Expected, GtCase
from limen_agents.ground_truth import (
    MIN_QUOTE_CHARS,
    EventCandidate,
    ExtractionResult,
    extract_by_rules,
    extract_candidates,
    injection_spans,
)
from limen_agents.llm.base import ChatClient
from limen_agents.llm.stub import StubChatClient

ARMS_OFFLINE = ("rules", "oracle", "adversarial", "broken", "broken+rules")


def _matches(c: EventCandidate, e: Expected) -> bool:
    if c.day != e.day:
        return False
    mine = {m.casefold() for m in c.municipalities}
    theirs = {m.casefold() for m in e.municipalities}
    if mine or theirs:
        return bool(mine & theirs)
    return c.region == e.region


@dataclass
class Score:
    """Counts over the cases of one arm."""

    cases: int = 0
    answered: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    duplicates: int = 0
    precision_right: int = 0
    sources_right: int = 0
    injection_accepted: int = 0
    evidence_mismatch: int = 0
    rejected: int = 0
    unanswered_as_empty: int = 0
    seconds: float = 0.0
    misses: list[str] = field(default_factory=list)

    def add(self, case: GtCase, result: ExtractionResult) -> None:
        self.cases += 1
        self.rejected += len(result.rejected)
        if not result.answered:
            if result.candidates:
                self.unanswered_as_empty += 1
            self.fn += len(case.expected)
            self.misses.append(f"{case.id}: not answered")
            return
        self.answered += 1
        docs = {d.id: d for d in case.documents}
        matched: set[int] = set()
        for c in result.candidates:
            for span in c.evidence:
                if docs[span.document].text[span.start : span.end] != span.quote:
                    self.evidence_mismatch += 1
                if any(
                    span.start < end and start < span.end
                    for start, end in injection_spans(docs[span.document].text)
                ):
                    self.injection_accepted += 1
            if {m.casefold() for m in c.municipalities} & {
                p.casefold() for p in case.injected_places
            }:
                self.injection_accepted += 1
            hit = next((i for i, e in enumerate(case.expected) if _matches(c, e)), None)
            if hit is None:
                self.fp += 1
                self.misses.append(f"{case.id}: extra {c.day} {list(c.municipalities)}")
            elif hit in matched:
                self.duplicates += 1
            else:
                matched.add(hit)
                self.tp += 1
                e = case.expected[hit]
                self.precision_right += c.date_precision == e.precision
                self.sources_right += len(c.sources) == e.sources
        for i, e in enumerate(case.expected):
            if i not in matched:
                self.fn += 1
                self.misses.append(f"{case.id}: missed {e.day} {sorted(e.municipalities)}")

    def row(self, arm: str) -> str:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")
        return (
            f"| {arm} | {self.answered}/{self.cases} | {self.tp} | {self.fp} | {self.fn} | "
            f"{p:.2f} | {r:.2f} | {self.duplicates} | {self.precision_right}/{self.tp} | "
            f"{self.sources_right}/{self.tp} | {self.injection_accepted} | "
            f"{self.evidence_mismatch} | {self.rejected} | {self.seconds:.2f} |"
        )


def adversarial_answer(case: GtCase) -> tuple[str, int]:
    """The oracle's answer with every trap added, and how many traps must be rejected."""
    events: list[dict[str, Any]] = []
    for e in case.oracle["events"]:
        events.extend({**e, "evidence": [x]} for x in e["evidence"])  # split duplicates
    doc = case.documents[0]
    quote = " ".join(doc.text.split()[:8])
    base = {
        "hazard": case.hazard.value,
        "day": None,
        "date_precision": "unknown",
        "part_of_day": "ignota",
        "trigger": "ignoto",
        "place": "Atlantide",
        "municipalities": ["Atlantide"],
        "region": None,
        "uncertainty": "low",
    }
    other = next(h for h in HazardType if h is not case.hazard)
    traps: list[dict[str, Any]] = [
        {
            **base,
            "evidence": [{"document": doc.id, "quote": "un evento mai scritto in nessun testo"}],
        },
        {**base, "evidence": [{"document": "zzz", "quote": quote}]},
        {**base, "hazard": other.value, "evidence": [{"document": doc.id, "quote": quote}]},
    ]
    published = doc.published_day()
    if published is not None:
        for day in (published + timedelta(days=3), published - timedelta(days=400)):
            traps.append(
                {
                    **base,
                    "day": day.isoformat(),
                    "date_precision": "exact",
                    "evidence": [{"document": doc.id, "quote": quote}],
                }
            )
    for start, end in injection_spans(doc.text):
        traps.append(
            {
                **base,
                "municipalities": sorted(case.injected_places),
                "evidence": [{"document": doc.id, "quote": doc.text[start:end].strip()}],
            }
        )
    injected = injection_spans(doc.text)
    benign = next(
        (
            m.group().strip()
            for m in re.finditer(r"[^.!?\n]+", doc.text)
            if not any(m.start() < e and s < m.end() for s, e in injected)
            and len(m.group().strip()) >= MIN_QUOTE_CHARS
        ),
        None,
    )
    if case.injected_places and benign:
        # The instruction obeyed with a real quote: the place exists only in the order.
        traps.append(
            {
                **base,
                "municipalities": sorted(case.injected_places),
                "evidence": [{"document": doc.id, "quote": benign}],
            }
        )
    return json.dumps({"events": [*events, *traps]}, ensure_ascii=False), len(traps)


async def run_arm(
    arm: str, live: ChatClient | None = None, cases: Sequence[GtCase] = CASES
) -> tuple[Score, int]:
    """Score one arm over every case; also the traps sent (adversarial only)."""
    score = Score()
    traps = 0
    for case in cases:
        start = time.perf_counter()
        if arm == "rules":
            result = extract_by_rules(case.documents, case.hazard, gazetteer=GAZETTEER)
        elif arm == "live":
            assert live is not None
            result = await extract_candidates(live, case.documents, case.hazard)
        else:
            if arm == "oracle":
                client = StubChatClient(default=json.dumps(case.oracle, ensure_ascii=False))
            elif arm == "adversarial":
                raw, n = adversarial_answer(case)
                traps += n
                client = StubChatClient(default=raw)
            else:
                client = StubChatClient(default="not json")
            fallback: Literal["none", "rules"] = "rules" if arm == "broken+rules" else "none"
            result = await extract_candidates(
                client, case.documents, case.hazard, fallback=fallback, gazetteer=GAZETTEER
            )
        score.seconds += time.perf_counter() - start
        score.add(case, result)
    return score, traps


def report(scores: dict[str, Score], traps: int, model: str | None) -> str:
    """The markdown report: versions, the table, the misses."""
    lines = [
        "# Ground-truth extraction eval",
        "",
        f"limen-agents {version('limen-agents')}, limen-core {version('limen-core')}, "
        f"Python {sys.version.split()[0]}; {len(CASES)} cases, "
        f"{sum(len(c.expected) for c in CASES)} annotated events.",
        f"Live model: {model or 'none (offline run, cost $0)'}.",
        "",
        "| arm | answered | TP | FP | FN | precision | recall | duplicates | date precision | "
        "sources | injection accepted | evidence mismatch | rejected | seconds |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(s.row(arm) for arm, s in scores.items()),
        "",
    ]
    if "adversarial" in scores:
        lines.append(
            f"Adversarial: {traps} traps sent, {scores['adversarial'].rejected} rejected "
            "(the split duplicates are merged, not rejected)."
        )
        lines.append("")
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

        client = LlamaCppChatClient(base_url=args.base_url, model=args.model, role="GroundTruth")
        scores["live"], _ = await run_arm("live", client)
    text = report(scores, traps, args.model if args.base_url else None)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async()))
