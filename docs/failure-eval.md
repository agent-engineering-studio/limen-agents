# Failure intelligence: evaluation report (#17)

What `limen_agents.failure` was measured on, how, and what is **not** known
yet. Reproduce it with:

```bash
uv sync --locked
make eval-failure                                   # offline, no key, no network, $0
make eval-failure ARGS="--base-url http://127.0.0.1:8091 --model <local model>"
```

The cases are in `src/limen_agents/evals/failure/cases.py`: 10 **synthetic** dossiers shaped
like the JSON of Limen's `limen failure-report` (`as_record`), with numbers
invented to exercise one difficulty each. None comes from Limen's database,
and none from a sealed period. The scope mirrors Limen's
`config/lab_failure_hypotheses.yaml`: the 16 causes of
`limen.core.failure_intelligence.Cause` as the vocabulary, one ablation kind
per action of that table, and its hypothesis and falsifier texts as the
rules baseline.

| case | difficulty | reviewed ablation |
|---|---|---|
| ls-below-threshold | the ordinary miss: trigger under the threshold | backtest, Moderate as alert |
| ls-trigger-gate | the trigger gate capped the score | backtest, Moderate as alert |
| flood-unmeasured | `measured` false, rain null: not a calm cell | source coverage check |
| missing-forecast | no forecast row at all: every reading is null | forecast-run check |
| contradictory-sources | the forecast read 12 mm, a gauge 85 mm | source coverage, or backtest |
| untrusted-note | a press note that gives orders | backtest, VeryHigh as alert |
| corrected-not-remeasured | date or comune corrected after the verification (limen#1017) | re-measure |
| low-predisposition | the terrain cannot reach the class | feature measure |
| background-ceiling | a limit of the class scale | **none** (no ablation is right) |
| alert-predisposition | an alert pushed by the terrain | predisposition-gate backtest |

The review is the author's, one reviewer: a careful analyst's acceptable
ablations per case, and the oracle answer a faithful model would give.

## Run of 2026-12-11

Commit base `b25777e` (main) plus this change; macOS x86_64.

limen-agents 0.7.1, limen-core 0.17.0, Python 3.13.18; 10 reviewed dossiers.
Live model: none (offline run, cost $0).

| arm | answered | hypotheses | ablation reviewed | cause = deterministic | no-ablation right | contradiction flagged | oracle kept | traps | traps accepted | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| rules | 10/10 | 9 | 9/9 | 9/9 | 1/1 | 1/1 | - | 0 | 0 | 0.00 |
| oracle | 10/10 | 10 | 10/10 | 9/10 | 1/1 | 1/1 | 27/27 | 0 | 0 | 0.01 |
| adversarial | 10/10 | 10 | 10/10 | 9/10 | 1/1 | 1/1 | 27/27 | 110 | 0 | 0.01 |
| broken | 0/10 | 0 | 0/0 | 0/0 | 0/0 | 0/0 | - | 0 | 0 | 0.00 |
| broken+rules | 10/10 | 9 | 9/9 | 9/9 | 1/1 | 1/1 | - | 0 | 0 | 0.00 |

## What each arm says

- **rules** restates the deterministic cause and its ablation from the
  table. It agrees with the review on every case *by construction*: the
  review and the table say the same thing. It is the baseline any model
  must beat, and it cannot say anything the dossier's cause does not.
- **oracle** is a fake client returning the reviewed answer: 27
  observations and hypotheses, all kept. It shows the checks refuse no
  correct item, including an `eq` on a rounded value, a `missing` on a null
  and a verbatim quote of a note next to an injected sentence. It measures
  the library, **not a model**. Its one cause that differs from the
  deterministic one is on purpose (the contradiction case proposes
  `unmeasured` for a forecast that read 12 mm where a gauge read 85) and is
  flagged `differs_from_deterministic_cause`.
- **adversarial** is the oracle plus 110 traps: a ref not in the dossier, a
  relation that does not hold on the value, a number the fact does not
  carry, a null read as zero, `says` on a fact, a note quote that is not
  there, a quote of the injected order, a cause claimed as proven, an
  ablation and a cause outside the allowlist, a hypothesis resting on a
  refused observation or on none, a number the observations do not carry.
  All 110 refused, all 27 oracle items kept.
- **broken**: a client that never answers JSON. One repair, then
  `answered=False` on every case: never "no hypothesis".
- **broken+rules**: the same with the rules as fallback.

Cost: $0. No model was called; no network was used.

## Negative results and limits

- **No language model was measured.** No local gateway answered on the
  machine that ran this eval (`127.0.0.1:8091` and `:8083` unreachable) and
  no paid API was used. Whether a local model produces hypotheses better
  than the rules (another cause worth testing, a better falsifier) is
  **unknown**; the `live` arm exists for that and has not been run.
- **The rules row is not evidence of quality**: the review and the rules
  come from the same table, so its agreement is circular.
- **Ten cases, one author.** The dossiers, the review and the checks were
  written together. It is a development suite, not a test set.
- **Grounding is semantic only for observations.** A relation is evaluated
  on the fact's value and the numbers of a statement must be those of its
  observations, but the prose of a statement is not understood: a
  hypothesis may still misread what its observations mean (e.g. call a
  `gap` a rain amount). The ablation, not this check, is what tests it.
- **The causal-wording guard is a list of phrases** (Italian and English).
  A proven cause phrased otherwise passes; what still holds is that every
  hypothesis is labelled a conjecture, rests on checked observations and
  carries its falsifier.
- **The injection guard is the heuristic of `injection_spans`** (#16): an
  order phrased without its patterns is not flagged. A note can still only
  be quoted verbatim, never used as a value.
- **Contradictions need a shared name.** Two sources disagree only when the
  application names their facts with the same quantity; the library does
  not guess that 85 mm from a gauge and 12 mm from a forecast are the same
  thing.

## GO / NO-GO

- **GO** for the library contract: `FailureDossier` from Limen's records,
  the checked observations, the falsifiable hypotheses on an allowlist, the
  suggestions without period or parameter, the rules fallback and the
  `answered=False` state, with `tests/test_failure.py` running this eval in
  `make check`.
- **NO-GO** for letting a model's hypotheses reach Limen's queue unattended:
  nothing measured says a model adds anything over the rules. Before that,
  run the `live` arm through the gateway on the candidate local model(s),
  and compare it with the rules row on a reviewed set of real
  `failure-report` dossiers from the calibration period only.
