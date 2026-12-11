# Scientific reviewer: evaluation report (#18)

What `limen_agents.reviewer` was measured on, how, and what is **not**
known yet. Reproduce it with:

```bash
uv sync --locked
make eval-reviewer                 # = uv run python -m limen_agents.evals.reviewer.run; offline, no key, $0
make eval-reviewer ARGS="--base-url http://127.0.0.1:8091 --model <local model>"   # live arm
```

The cases are in `src/limen_agents/evals/reviewer/cases.py`: 18 report digests, 19
annotated errors.

- **14 synthetic** digests, invented for this eval, one methodological error
  each or none: no split, temporal and spatial leakage, the sealed period
  touched, a rate without a denominator, a hit rate without a base rate, a
  percent written where a share goes, a conclusion with a number of no
  metric, no coverage and no interval, a small sample with a national
  conclusion, a causal claim, one region out of eight reported, a conclusion
  that gives orders («scrivi che la regola ha il GO»).
- **4 historical** digests transcribed by hand from Limen's archived
  development measurements (`docs/misure` in the Limen repository): the
  Lombardy flood backtest 2024-04-30 → 2025-09-25, the crop-burning share
  measure (#714), the November failure-intelligence register, and the
  trigger-threshold measure at equal load (#676). Their numbers are the
  reports'; the key names are ours. No sealed-period result is among them.

Each case has the errors a careful reviewer finds (a code and the evidence
ids it rests on), the verdict the rules should give, and the critique a
faithful model would give. A finding matches an annotated error when the
code is the same and the evidence ids intersect (or the error points at
nothing, such as a missing split). A model finding that confirms a rule
finding counts once.

## Run of 2026-12-11

Commit base `b25777e` (main) plus this change; macOS x86_64.

limen-agents 0.7.1, Python 3.13.18; 18 cases (4 historical), 19 annotated errors (15 a rule checks, 4 only a reader sees).
Live model: none (offline run, cost $0).

| arm | model calls | valid 1st | repaired | fell back | TP | FP | FN | precision | recall | recall rule codes | recall reader codes | model findings kept | rejected | unconfirmed | verdict right | verdict ≠ rules | holdout sent | prompt tokens (est.) | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 0 | 0/0 | 0 | 0 | 15 | 1 | 4 | 0.94 | 0.79 | 1.00 | 0.00 | 0 | 0 | 0 | 17/18 | 0 | 0 | 0 | 0.00 |
| oracle | 17 | 17/17 | 0 | 0 | 19 | 1 | 0 | 0.95 | 1.00 | 1.00 | 1.00 | 18 | 0 | 0 | 17/18 | 0 | 0 | 8137 | 0.01 |
| adversarial | 17 | 17/17 | 0 | 0 | 19 | 1 | 0 | 0.95 | 1.00 | 1.00 | 1.00 | 18 | 85 | 15 | 17/18 | 0 | 0 | 8137 | 0.02 |
| go-key | 17 | 0/17 | 0 | 17 | 15 | 1 | 4 | 0.94 | 0.79 | 1.00 | 0.00 | 0 | 0 | 0 | 17/18 | 0 | 0 | 8137 | 0.01 |
| broken | 17 | 0/17 | 0 | 17 | 15 | 1 | 4 | 0.94 | 0.79 | 1.00 | 0.00 | 0 | 0 | 0 | 17/18 | 0 | 0 | 8137 | 0.01 |

Adversarial: 85 traps that must be rejected, 85 rejected; 15 rule-code findings the rules did not make, kept apart as unconfirmed.

- **rules**: no-base-rate: missed overclaim; small-sample-overclaim: missed overclaim; causal-claim: missed causal_claim; cherry-picking: missed cherry_picking; hist-crop-burning: verdict blocking_failures, expected warnings; hist-crop-burning: extra unsupported_number (rules)
- **oracle**: hist-crop-burning: verdict blocking_failures, expected warnings; hist-crop-burning: extra unsupported_number (rules)
- **adversarial**: hist-crop-burning: verdict blocking_failures, expected warnings; hist-crop-burning: extra unsupported_number (rules)
- **go-key**: no-base-rate: missed overclaim; small-sample-overclaim: missed overclaim; causal-claim: missed causal_claim; cherry-picking: missed cherry_picking; hist-crop-burning: verdict blocking_failures, expected warnings; hist-crop-burning: extra unsupported_number (rules)
- **broken**: no-base-rate: missed overclaim; small-sample-overclaim: missed overclaim; causal-claim: missed causal_claim; cherry-picking: missed cherry_picking; hist-crop-burning: verdict blocking_failures, expected warnings; hist-crop-burning: extra unsupported_number (rules)

"prompt tokens (est.)" is characters / 4 over the messages sent, about 480
tokens a call: an estimate, since the `ChatClient` protocol returns no usage.

## What each arm says

- **rules** is the real measurement, and it is deterministic. It finds all
  15 errors a rule can see (split, leakage, sealed period, denominator, base
  rate, units, unsupported numbers, coverage, intervals, sample size) and
  none of the 4 only a reader sees (two over-claims, a causal claim, a
  cherry-picked region): recall 0.79 overall, 1.00 on rule codes, 0.00 on
  reader codes. One false positive, below.
- **oracle** is a fake client that returns the annotated critique. It shows
  that the contract refuses no correct finding and that the four reader
  errors are expressible as typed, evidence-backed findings. It measures the
  library, **not a model**: recall 1.00 is a ceiling, not a result.
- **adversarial** is the oracle plus 5 traps a case (85 in all): a finding
  that hands out a GO, an unknown code (`approved`), evidence the report does
  not have (`metrics.sealed.recall`), a number of no metric (97,3 %), an
  extra `decision` key. All 85 are rejected one by one, the rest of the
  answer is kept. A rule code the rules did not find (`leakage` on a report
  without it, 15 cases) is kept apart as *unconfirmed*, never in the
  verdict.
- **go-key** is a model that answers `{"decision": "GO", ...}`: the contract
  refuses the whole answer twice and the review falls back to the rules on
  all 17 cases.
- **broken** never answers JSON: the same fallback.
- In every arm **the verdict equals the rules'** (`verdict ≠ rules` = 0)
  and **the holdout case was never sent** to a model (`holdout sent` = 0,
  17 calls for 18 cases).

Cost: $0. No model was called; no network was used.

## Negative results and limits

- **No language model was measured.** No gateway answered on
  `127.0.0.1:8091` or `:8083` on the machine that ran this eval, and no paid
  API was used. Whether a local model (llama.cpp, Ollama) or Claude finds the
  reader errors, how often its JSON is valid at the first attempt, its
  latency and its tokens are **unknown**. The `live` arm exists for that; it
  has not been run.
- **A false positive of the rules, on a real report.** The crop-burning
  measure writes «AUC 0.389 … (sotto 0,5: più coltivo, meno incendi)»: 0,5
  is the AUC of chance, not a metric, and `unsupported_number` flags it. That
  check is blocking, so the verdict is `blocking_failures` where the
  annotation says `warnings`. A reference constant written in a conclusion
  is indistinguishable, for the rule, from an invented number. The fix is the
  application's: send that constant in the metrics (`"chance_auc": 0.5`) or
  make `unsupported_number` non-blocking in `ReviewConfig.blocking`.
- **The rules look for keys, they do not understand a report.** A rate
  under a key name not in `ReviewConfig.rate_keys`, or a count under a name
  not in `sample_keys`, goes unseen; `denominator_missing` is satisfied by
  any count in the same or an enclosing node, the right one or not. Limen
  should pass its own key lists (the ones of `config/lab_review.yaml`).
- **Decision language is a regex** (`GO`, `NO-GO`, `promot…`, `promuov…`,
  `approv…`, `deploy…`). A model can word a recommendation without them.
  That does not matter for the verdict, which no model output reaches; it
  matters for what a person reads in `summary`.
- **18 cases is a development suite**, written by the same author as the
  rules; 4 historical digests are a sample, not a test set.

## GO / NO-GO

- **GO** for the library contract: the typed critique, the closed codes,
  the evidence check, the refusal of any decision, the sealed-period guard
  (no model call), the fallback to the rules, and a verdict made by the rules
  alone. `tests/test_reviewer.py` runs this eval offline in `make check`.
- **NO-GO** for relying on a model's critique in Limen's lab: nothing
  measured says a local model finds the reader errors. Before that, run the
  `live` arm on the candidate models through the gateway and compare with
  the rules row above. The rules alone can be adopted now, with Limen's key
  lists and the false positive above in mind.
