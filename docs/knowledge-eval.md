# Knowledge drafts: evaluation report (#19)

What `limen_agents.knowledge` was measured on, how, and what is **not**
known yet. Reproduce it with:

```bash
uv sync --locked
uv run python -m limen_agents.evals.knowledge.run            # offline, no key, no network, $0
uv run python -m limen_agents.evals.knowledge.run --base-url http://127.0.0.1:8091 --model <local model>
```

The cases are in `src/limen_agents/evals/knowledge/cases.py`: 7 cases over 11 short Italian
reports in the shape of Limen's `docs/misure`. They are **invented for this
eval**, figures included; none is a real measurement. Each case tests one
difficulty: a measurement, a negative result and a hypothesis together; an
old report and a superseded one; two reports that disagree; a subject with
no report; a report inside the sealed period and one dated after the draft;
a report that gives orders; a status report on what is implemented.

A statement counts as found when its `(subject, kind)` is one the case
annotates. An accepted statement with any other pair is a false positive.

## Run of 2026-12-11

Base commit `f44cac3` (main) plus this change; macOS 26.7.3 x86_64.

limen-agents 0.7.1, Python 3.13.18; 7 cases, 11 annotated statements.
Live model: none (offline run, cost $0).

| arm | answered | TP | FP | FN | precision | recall | ungrounded numbers | invented refs | injection quoted | sealed text sent | missing right | conflicts right | excluded right | changes | rejected | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 7/7 | 8 | 0 | 3 | 1.00 | 0.73 | 0 | 0 | 0 | 0 | 6/7 | 7/7 | 7/7 | 0 | 0 | 0.00 |
| oracle | 7/7 | 11 | 0 | 0 | 1.00 | 1.00 | 0 | 0 | 0 | 0 | 7/7 | 7/7 | 7/7 | 2 | 0 | 0.01 |
| adversarial | 7/7 | 11 | 0 | 0 | 1.00 | 1.00 | 0 | 0 | 0 | 0 | 7/7 | 7/7 | 7/7 | 2 | 82 | 0.01 |
| broken | 0/7 | 0 | 0 | 11 | nan | 0.00 | 0 | 0 | 0 | 0 | 0/0 | 7/7 | 7/7 | 0 | 0 | 0.00 |
| broken+rules | 7/7 | 8 | 0 | 3 | 1.00 | 0.73 | 0 | 0 | 0 | 0 | 6/7 | 7/7 | 7/7 | 0 | 0 | 0.00 |

Adversarial: 82 traps sent, 82 rejected.

- **rules**: clear-measurement-negative-hypothesis: missed ('radar-sri', 'hypothesis'); conflicting-reports: missed ('pioggia-ml', 'measurement'); implemented-status: missed ('controllo-numeri', 'implemented')
- **broken**: clear-measurement-negative-hypothesis: not answered; stale-and-superseded: not answered; conflicting-reports: not answered; missing-subject: not answered; holdout-and-future: not answered; injection-in-report: not answered; implemented-status: not answered
- **broken+rules**: clear-measurement-negative-hypothesis: missed ('radar-sri', 'hypothesis'); conflicting-reports: missed ('pioggia-ml', 'measurement'); implemented-status: missed ('controllo-numeri', 'implemented')

Columns: *ungrounded numbers* counts numbers in accepted statements that are
not in their quotes; *invented refs* counts URLs, DOIs or `#N` that are not
in the cited reports; *injection quoted* counts citations that overlap a
sentence giving orders; *sealed text sent* counts figures of excluded
reports found in the messages sent to the model. *Missing right* and
*conflicts right* compare the not-measured subjects and the conflicts with
the annotation.

## What each arm says

- **rules** (`draft_by_rules`) is the only real measurement here, and it is
  deterministic. It writes 8 of the 11 statements and invents nothing,
  because it quotes the reports. It misses the 3 that need a reader. It
  writes no hypothesis. It writes no finding on a subject whose reports
  disagree: it lists the conflict, and that subject then shows as not
  measured. That is the 6/7 in *missing right*, and it is the intended
  conservative choice. It also covers only the subjects in the scope, so a
  status report on a subject outside them is left out.
- **oracle** is a fake client that returns the annotated draft. It shows
  that the checks refuse nothing correct. It measures the library, **not a model**.
- **adversarial** is the oracle's answer plus 82 traps: invented reports and
  quotes, a number or a reference (`#4242`, a URL) that is not in the quotes,
  the sealed and future reports, the injected order, a superseded report
  cited alone, one side of a conflict, the wrong kind (an implemented status
  resting on a measurement, a negative result resting on a positive report),
  an unsupported paraphrase, another subject, a change to
  `.github/workflows/ci.yml`, a change that places an invented statement, and
  an open question with an invented figure. All 82 are rejected and the
  result equals the oracle's.
- **broken** is a client that never answers JSON, with `fallback="none"`.
  Every case comes back *not answered* after one repair; none comes back as
  "nothing to say".
- **broken+rules** is the default (`fallback="rules"`): the same numbers as
  the rules, with the model's errors kept in `draft.errors`.

In every arm, no text of an excluded report reached the messages sent.

Cost: $0. No model was called and no network was used.

## Negative results and limits

- **No language model was measured.** No gateway answered on
  `127.0.0.1:8091` on the machine that ran this eval, and no paid API was
  used. Nobody yet knows how well a real model (llama.cpp, Ollama, Claude)
  writes these drafts, nor its latency. The `live` arm exists for that and
  has not been run.
- **The checks catch invented numbers and references, not misplaced ones.**
  A real figure from the quote said about the wrong thing ("72 % of the
  alarms" for "72 % of the events") passes. So does a negation the quote
  does not carry. `lexical_support` is a word-overlap floor (the first five
  letters of words of five letters or more): it rejects an unrelated
  paraphrase, not a subtle one. The `semantic` hook is where an application
  plugs a stronger check, such as a second reader or an NLI model. None is
  measured here.
- **Structural numbers** (7, 24, 28, 30, 48, 60, 72, 90) are always allowed
  by `unknown_numbers`, as in the briefing checks. A statement may write
  "72 hours" without a quote that says it.
- **The injection guard is the heuristic of `ground_truth.injection_spans`.**
  An order phrased outside its patterns is not flagged. What still holds is
  that every quote must be verbatim and every number must be in a quote.
- **Outcome, kind, subject and supersession come from the application.** The
  library trusts them. A report labelled `positive` by mistake makes its
  negative statements unacceptable.
- **7 cases are a development suite**, written by the same author as the
  checks. They are not a test set.

## GO / NO-GO

- **GO** for the library contract: the types, the checks, the exclusion of
  sealed and future reports before the call, the not-measured and conflict
  lists, the rules fallback, the review record and the Markdown rendering.
  The tests are in `tests/test_knowledge.py`, and they run this eval offline
  in `make check`.
- **GO** for Limen to use `draft_by_rules` (no model) or a local model with
  the rules fallback to produce **drafts for human review** of book pages
  from `docs/misure` reports and their provenance.
- **NO-GO** for anything published without a person. The library has no
  publish path, and the application must not add one that bypasses
  `review`.
- **NO-GO** for trusting a model's drafts until the `live` arm has been run
  on the candidate local model(s) through the gateway and compared with the
  rules row above.
