"""The scientific reviewer (#18): rules decide the verdict, the model only adds."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest

from limen_agents.evals.reviewer import run as rv_eval
from limen_agents.evals.reviewer.cases import CASES
from limen_agents.llm import StubChatClient
from limen_agents.research import ContractError
from limen_agents.reviewer import (
    ERROR_CODES,
    Period,
    ReportDigest,
    ReviewConfig,
    check_report,
    parse_critique,
    prompt_of,
    review_report,
    unsupported_numbers,
    verdict_of,
)


def _p(a: str, b: str) -> Period:
    return Period(date.fromisoformat(a), date.fromisoformat(b))


GOOD = ReportDigest(
    "r1",
    "benchmark",
    {
        "test": {
            "recall": 0.62,
            "events": 48,
            "load": 0.1,
            "interval": {"low": 0.48, "high": 0.75},
            "not_measured": 0.03,
        }
    },
    claims={"c1": "Recall del 62% a carico del 10% (2024-01-01, EMSR659, #826)."},
    units={"load": "share"},
    calibration=_p("2019-01-01", "2019-12-31"),
    test=_p("2024-01-01", "2024-12-31"),
    chooses=True,
)
SEALED = ReviewConfig(sealed=_p("2026-06-01", "2026-12-31"))


def _codes(d: ReportDigest, cfg: ReviewConfig | None = None) -> set[str]:
    return {f.code for f in check_report(d, cfg)}


def _answer(*findings: dict[str, Any], summary: str = "In ordine.", **extra: Any) -> str:
    return json.dumps({"findings": list(findings), "summary": summary, **extra})


def test_a_complete_report_passes_every_rule() -> None:
    assert check_report(GOOD, SEALED) == ()
    assert verdict_of(()) == "ok"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"calibration": None, "test": None}, "split_missing"),
        ({"calibration": _p("2019-01-01", "2024-03-01")}, "leakage"),
        ({"test": _p("2026-01-01", "2026-07-01")}, "holdout_touched"),
        ({"metrics": {"test": {"recall": 0.6, "load": 0.1}}}, "denominator_missing"),
        ({"metrics": {"recall": 0.6, "events": 30}}, "base_rate_missing"),
        ({"metrics": {"recall": 62, "events": 30, "load": 0.1}}, "unit_inconsistent"),
        ({"claims": {"c1": "Recall del 71%."}}, "unsupported_number"),
        ({"metrics": {"recall": 0.6, "events": 30, "load": 0.1}}, "coverage_missing"),
        ({"metrics": {"recall": 0.6, "events": 30, "load": 0.1}}, "interval_missing"),
        ({"metrics": {"recall": 0.6, "events": 3, "load": 0.1}}, "sample_too_small"),
    ],
)
def test_each_rule_finds_its_error(change: dict[str, Any], code: str) -> None:
    fields = {
        "id": GOOD.id,
        "kind": GOOD.kind,
        "metrics": GOOD.metrics,
        "claims": {},
        "units": GOOD.units,
        "calibration": GOOD.calibration,
        "test": GOOD.test,
        "chooses": True,
    }
    assert code in _codes(ReportDigest(**{**fields, **change}), SEALED)  # type: ignore[arg-type]


def test_units_and_regions() -> None:
    d = ReportDigest(
        "r",
        "measure",
        {"auc": 0.7, "cells": 120, "pct": 140, "count": 2.5, "coverage": 0.9},
        units={"pct": "percent", "count": "count"},
        calibration_regions=frozenset({"a", "b"}),
        test_regions=frozenset({"b", "c"}),
        chooses=True,
    )
    findings = check_report(d)
    assert [f.evidence for f in findings if f.code == "unit_inconsistent"] == [
        ("metrics.pct",),
        ("metrics.count",),
    ]
    leak = next(f for f in findings if f.code == "leakage")
    assert leak.evidence == ("split.calibration_regions", "split.test_regions")
    assert "split.test_regions" in d.evidence_ids()


def test_numbers_ignore_days_and_identifiers_and_read_shares_as_percent() -> None:
    assert unsupported_numbers(GOOD.claims["c1"], GOOD) == []
    assert unsupported_numbers("Recall del 63% su 48 eventi.", GOOD) == ["63"]


def test_verdicts() -> None:
    d = ReportDigest("r", "backtest", {"recall": 0.6, "events": 30, "load": 0.1})
    assert verdict_of(check_report(d)) == "warnings"
    no_split = ReportDigest("r", "benchmark", GOOD.metrics, units=GOOD.units, chooses=True)
    assert verdict_of(check_report(no_split)) == "blocking_failures"


def test_the_critique_contract() -> None:
    ok = {"code": "overclaim", "evidence": ["claim:c1"], "claim": "Conclusione troppo forte."}
    c = parse_critique(_answer(ok), GOOD)
    assert [f.code for f in c.findings] == ["overclaim"] and c.rejected == ()
    for raw in (
        "not json",
        "[]",
        _answer(ok, decision="GO"),
        json.dumps({"findings": {}, "summary": 1}),
        _answer(summary="Si può dare il GO."),
        _answer(summary="Recall reale del 99%."),
        _answer(*[ok] * 11),
    ):
        with pytest.raises(ContractError):
            parse_critique(raw, GOOD)


@pytest.mark.parametrize(
    "bad",
    [
        {"code": "approved", "evidence": ["claim:c1"], "claim": "Bene."},
        {"code": "other", "evidence": ["metrics.sealed.recall"], "claim": "Bene."},
        {"code": "other", "evidence": [], "claim": "Bene."},
        {"code": "other", "evidence": ["claim:c1"], "claim": ""},
        {"code": "other", "evidence": ["claim:c1"], "claim": "Merita la promozione."},
        {"code": "other", "evidence": ["claim:c1"], "claim": "Recall del 97%."},
        {"code": "other", "evidence": ["claim:c1"], "claim": "Bene.", "decision": "GO"},
        "a string",
    ],
)
def test_a_bad_finding_is_rejected_alone(bad: Any) -> None:
    good = {"code": "causal_claim", "evidence": ["claim:c1"], "claim": "Causa non provata."}
    c = parse_critique(_answer(good, bad), GOOD)
    assert [f.code for f in c.findings] == ["causal_claim"]
    assert [r.index for r in c.rejected] == [1] and c.rejected[0].reasons


async def test_without_a_client_the_rules_alone() -> None:
    r = await review_report(GOOD, None, config=SEALED)
    assert r.verdict == "ok" and r.mode == "rules" and not r.model_called


async def test_the_model_adds_but_never_changes_the_verdict() -> None:
    d = ReportDigest("r", "backtest", {"recall": 0.6, "events": 30, "load": 0.1})
    answer = _answer(
        {"code": "interval_missing", "evidence": ["metrics.recall"], "claim": "Nessun intervallo."},
        {"code": "leakage", "evidence": ["metrics.recall"], "claim": "Forse una fuga."},
        {"code": "overclaim", "evidence": ["metrics.recall"], "claim": "Troppo sicuro."},
    )
    client = StubChatClient(default=answer)
    r = await review_report(d, client)
    rules = await review_report(d)
    assert r.verdict == rules.verdict == "warnings"
    assert r.mode == "model" and r.model == client.model and r.attempts == 1
    assert {f.code: f.status for f in r.model_findings} == {
        "interval_missing": "confirmed",
        "overclaim": "advisory",
    }
    assert [f.code for f in r.unconfirmed] == ["leakage"]
    assert r.blocking_failures == ()
    assert [f.source for f in r.findings][-2:] == ["model", "model"]
    assert not hasattr(r, "decision")


async def test_the_sealed_period_is_never_sent() -> None:
    d = ReportDigest(
        "r", "benchmark", GOOD.metrics, test=_p("2026-01-01", "2026-07-01"), units=GOOD.units
    )
    client = StubChatClient(default=_answer())
    r = await review_report(d, client, config=SEALED)
    assert r.verdict == "refused_holdout" and client.calls == [] and not r.model_called
    assert r.blocking_failures == ("holdout_touched",)


async def test_a_go_key_or_broken_json_falls_back_to_the_rules() -> None:
    for default in (_answer(decision="GO"), "not json"):
        client = StubChatClient(default=default)
        r = await review_report(GOOD, client, config=SEALED)
        assert r.fell_back and r.attempts == 2 and r.mode == "rules" and r.verdict == "ok"
        assert r.model_findings == () and r.summary is None and len(client.calls) == 2


async def test_one_repair_then_accepted() -> None:
    client = StubChatClient(canned_responses=["nope", _answer()])
    r = await review_report(GOOD, client, config=SEALED)
    assert r.attempts == 2 and not r.fell_back and r.summary == "In ordine."


async def test_a_provider_error_falls_back() -> None:
    class Down(StubChatClient):
        async def chat(self, *_: Any, **__: Any) -> str:
            raise TimeoutError("down")

    r = await review_report(GOOD, Down(), config=SEALED)
    assert r.fell_back and r.verdict == "ok" and r.errors


def test_the_prompt_carries_data_and_no_sealed_dates() -> None:
    system, user = prompt_of(GOOD, SEALED)
    assert "never decide" in system.content and "GO" in system.content
    data = json.loads(user.content.split("\n", 1)[1])
    assert data["metrics"][0] == {"id": "metrics.test.recall", "value": 0.62}
    assert "2026-06-01" not in user.content
    assert set(data) == {"report", "kind", "periods", "regions", "units", "metrics", "claims",
                         "rule_findings"}  # fmt: skip


def test_codes_are_closed() -> None:
    assert "go" not in ERROR_CODES and "approved" not in ERROR_CODES


async def test_the_offline_eval_holds_its_floors() -> None:
    scores = {arm: (await rv_eval.run_arm(arm))[0] for arm in rv_eval.ARMS_OFFLINE}
    expected = sum(len(c.expected) for c in CASES)
    _, traps = await rv_eval.run_arm("adversarial")
    assert scores["adversarial"].rejected == traps
    for s in scores.values():
        assert s.verdict_changed == 0 and s.holdout_sent == 0
    for arm in ("oracle", "adversarial"):
        assert scores[arm].tp == expected and scores[arm].fp <= 1, scores[arm].misses
    for arm in ("go-key", "broken"):
        assert scores[arm].fell_back == scores[arm].model_calls > 0
    rules = scores["rules"]
    assert rules.fn_rule == 0 and rules.tp_model == 0 and rules.fp <= 1  # as measured today
    text = rv_eval.report(scores, traps, None)
    assert "| adversarial |" in text and "cost $0" in text


async def test_the_eval_entry_point_writes_its_report(tmp_path: Any) -> None:
    out = tmp_path / "r.md"
    assert await rv_eval.main_async(["--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Scientific-reviewer eval")
