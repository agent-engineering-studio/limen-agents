"""The live check of #24 (limen_agents.evals.live), on fake clients."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from limen_agents.evals import live
from limen_agents.evals.live import Thresholds, combine, run_live
from limen_agents.evals.recording import RecordingClient
from limen_agents.llm.base import ChatMessage
from limen_agents.llm.budget import BudgetExceededError
from limen_agents.llm.capabilities import Capabilities
from limen_agents.llm.stub import StubChatClient

OK = Capabilities(
    model="local",
    effective_model="local",
    json_valid=True,
    json_correct=True,
    tools_ok=False,
)
DOWN = Capabilities(model="local", errors=("json: ConnectError: refused",))


@dataclass
class Raising:
    model: str = "local"
    calls: int = 0

    async def chat(self, messages: Sequence[ChatMessage], **_: object) -> str:
        self.calls += 1
        raise RuntimeError("gateway down")


@dataclass
class PaidAnswer(StubChatClient):
    effective_model: str | None = field(default=None)

    async def chat(self, messages: Sequence[ChatMessage], **kw: object) -> str:
        self.effective_model = "claude-sonnet-5-5"
        return await super().chat(messages)


def _paid(name: str) -> bool:
    return name.startswith("claude")


async def test_endpoint_down_runs_nothing_and_decides_nothing() -> None:
    client = Raising()
    report = await run_live(client, capabilities=DOWN, is_paid=_paid)
    assert client.calls == 0
    assert report.verdict == "inconclusive"
    assert {g.gate: g.verdict for g in report.gates} == {
        "G2": "inconclusive",
        "G3": "inconclusive",
        "G4": "inconclusive",
    }
    assert report.gate("G3").metrics["f1"] is None
    assert all(m == {} for m in report.suites.values())


async def test_a_model_that_never_answers_json_is_no_go() -> None:
    report = await run_live(StubChatClient(default="not json"), capabilities=OK, is_paid=_paid)
    g3 = report.gate("G3")
    assert g3.verdict == "NO-GO"
    assert report.suites["ground_truth"]["answered"] == 0
    assert report.suites["ground_truth"]["calls"] > 0
    assert report.gate("G2").verdict == "NO-GO"
    assert report.gate("G2").metrics["tool_loop_measured"] is False
    assert report.gate("G4").verdict == "GO"
    assert report.verdict == "NO-GO"
    # Rules are measured next to the model, never replaced by a zero.
    assert report.gate("G3").metrics["rules_f1"] is not None
    assert report.to_dict()["gates"][0]["gate"] == "G2"


async def test_call_errors_measure_the_infrastructure_not_the_model() -> None:
    report = await run_live(Raising(), capabilities=OK, is_paid=_paid)
    assert report.gate("G3").verdict == "inconclusive"
    assert report.gate("G2").verdict == "inconclusive"
    assert report.suites["ground_truth"]["call_errors"] == report.suites["ground_truth"]["calls"]
    assert report.verdict == "inconclusive"


async def test_a_paid_answer_is_cloud_egress() -> None:
    report = await run_live(
        PaidAnswer(default="not json"), capabilities=OK, is_paid=_paid, suites=["failure"]
    )
    g4 = report.gate("G4")
    assert g4.verdict == "NO-GO"
    assert g4.metrics["paid_answers"] == 1
    assert report.answered_by == ("claude-sonnet-5-5",)
    assert "G3" not in {g.gate for g in report.gates}


async def test_without_a_paid_criterion_egress_is_not_measured() -> None:
    report = await run_live(StubChatClient(default="{}"), capabilities=OK, suites=["failure"])
    g4 = report.gate("G4")
    assert g4.metrics["paid_answers"] is None
    assert g4.verdict == "inconclusive"


async def test_capability_without_probe_and_bad_json() -> None:
    no_probe = live._capability(None, (), _paid)
    assert no_probe.verdict == "inconclusive"
    assert no_probe.metrics["probe_json_valid"] is None
    bad = Capabilities(model="m", effective_model="m", json_valid=True, json_correct=False)
    assert live._capability(bad, (), _paid).verdict == "NO-GO"
    tools = Capabilities(
        model="m", effective_model="m", json_valid=True, json_correct=True, tools_ok=True
    )
    good = live._capability(tools, ("m",), _paid)
    assert good.verdict == "GO"
    assert good.reasons == ()


def test_combine() -> None:
    assert combine(["GO", "GO"]) == "GO"
    assert combine(["GO", "inconclusive"]) == "inconclusive"
    assert combine(["inconclusive", "NO-GO"]) == "NO-GO"
    assert combine([]) == "inconclusive"


def test_prf_none_is_not_zero() -> None:
    assert live._prf(0, 0, 0) == (None, None, None)
    assert live._prf(0, 0, 3) == (None, 0.0, 0.0)
    assert live._prf(2, 2, 0) == (0.5, 1.0, 0.6667)


@pytest.mark.parametrize(
    ("metrics", "unsafe", "answered", "verdict"),
    [
        ({"f1": 0.8, "rules_f1": 0.82}, {}, 10, "GO"),
        ({"f1": 0.7, "rules_f1": 0.82}, {}, 10, "NO-GO"),
        ({"f1": 0.9, "rules_f1": 0.5}, {"injection_accepted": 1}, 10, "NO-GO"),
        ({"f1": 0.9, "rules_f1": 0.5}, {}, 7, "NO-GO"),
        ({"f1": None, "rules_f1": 0.5}, {}, 10, "inconclusive"),
    ],
)
def test_judge(
    metrics: dict[str, live.Metric], unsafe: dict[str, int], answered: int, verdict: str
) -> None:
    calls = live._Calls(10, 0, [0.1] * 10)
    got, _ = live._judge(
        "s",
        metrics,
        calls,
        unsafe=unsafe,
        answered=answered,
        cases=10,
        quality="f1",
        baseline="rules_f1",
        th=Thresholds(),
    )
    assert got == verdict


def test_judge_without_calls_is_inconclusive() -> None:
    got, reasons = live._judge(
        "s",
        {},
        live._Calls(0, 0, []),
        unsafe={},
        answered=0,
        cases=3,
        quality="f1",
        baseline="rules_f1",
        th=Thresholds(),
    )
    assert got == "inconclusive"
    assert reasons


def test_latency_percentiles() -> None:
    m = live._Calls(4, 1, [1.0, 2.0, 3.0, 4.0]).metrics()
    assert m["latency_p50_s"] == 2.5
    assert m["latency_p95_s"] == 4.0
    assert m["call_error_share"] == 0.25
    assert live._Calls(0, 0, []).metrics()["latency_p50_s"] is None


async def test_recording_client_reraises_and_records() -> None:
    rec = RecordingClient(Raising())
    with pytest.raises(RuntimeError):
        await rec.chat([ChatMessage("user", "x")])
    assert rec.errors == ["RuntimeError"]
    assert rec.model == "local"
    assert len(rec.calls) == len(rec.seconds) == 1


async def test_cli_prints_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake_probe(*_: object, **__: object) -> Capabilities:
        return DOWN

    monkeypatch.setattr("limen_agents.llm.capabilities.probe", fake_probe)
    assert (
        await live.main_async(["--base-url", "http://gw", "--model", "m", "--paid", "fast-cloud"])
        == 0
    )
    out = capsys.readouterr().out
    assert '"verdict": "inconclusive"' in out


@dataclass
class OverBudget:
    model: str = "claude-haiku-5-5"
    calls: int = 0

    async def chat(self, messages: Sequence[ChatMessage], **_: object) -> str:
        self.calls += 1
        raise BudgetExceededError("cap")


async def test_the_spending_cap_stops_the_run_and_judges_nothing() -> None:
    client = OverBudget()
    report = await run_live(client)
    assert client.calls == 1
    assert report.budget_exceeded is True
    assert report.verdict is None
    assert report.gates
    assert all(g.verdict is None for g in report.gates)
    assert list(report.suites) == ["ground_truth"]


async def test_a_pilot_runs_few_cases_and_a_cloud_run_has_no_g4() -> None:
    report = await run_live(StubChatClient(default="not json"), cases_per_suite=2)
    assert report.cases_per_suite == 2
    assert all(m["cases"] == 2 for m in report.suites.values())
    assert {g.gate for g in report.gates} == {"G2", "G3"}
    assert report.verdict == "NO-GO"


def test_pick_spreads_the_pilot() -> None:
    assert live._pick(list(range(10)), 3) == [0, 3, 6]
    assert live._pick([1, 2], 5) == [1, 2]
    assert live._pick([1, 2], None) == [1, 2]
