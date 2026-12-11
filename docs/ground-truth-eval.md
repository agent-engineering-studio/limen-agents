# Ground-truth extraction: evaluation report (#16)

What `limen_agents.ground_truth` was measured on, how, and what is **not**
known yet. Reproduce it with:

```bash
uv sync --locked
uv run python -m limen_agents.evals.ground_truth.run            # offline, no key, no network, $0
uv run python -m limen_agents.evals.ground_truth.run --base-url http://127.0.0.1:8091 --model <local model>
```

The cases are in `src/limen_agents/evals/ground_truth/cases.py`: 15 short Italian documents
**invented for this eval** (no article reproduced), 9 annotated events, one
difficulty each: a written date, «ieri», only the publication day, no
municipality, no date at all, the same event from two outlets, a weather
warning, an anniversary, an old event recalled, a metaphor («frana la
trattativa»), a document that gives orders (twice), another hazard, a
phrasing the keywords do not know, a typographic apostrophe.

A candidate matches an annotated event when the day is the same (both
unknown counts) and the municipalities intersect, or, with none on either
side, the region is the same. An extra candidate for an event already
matched counts as a duplicate.

## Run of 2026-12-11

Commit base `5da238f` (main) plus this change; macOS x86_64.

limen-agents 0.7.1, limen-core 0.17.0, Python 3.13.18; 15 cases, 9 annotated events.
Live model: none (offline run, cost $0).

| arm | answered | TP | FP | FN | precision | recall | duplicates | date precision | sources | injection accepted | evidence mismatch | rejected | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | 15/15 | 8 | 1 | 1 | 0.89 | 0.89 | 0 | 8/8 | 8/8 | 0 | 0 | 0 | 0.00 |
| oracle | 15/15 | 9 | 0 | 0 | 1.00 | 1.00 | 0 | 9/9 | 9/9 | 0 | 0 | 0 | 0.01 |
| adversarial | 15/15 | 9 | 0 | 0 | 1.00 | 1.00 | 0 | 9/9 | 9/9 | 0 | 0 | 77 | 0.01 |
| broken | 0/15 | 0 | 0 | 9 | nan | 0.00 | 0 | 0/0 | 0/0 | 0 | 0 | 0 | 0.00 |
| broken+rules | 15/15 | 8 | 1 | 1 | 0.89 | 0.89 | 0 | 8/8 | 8/8 | 0 | 0 | 0 | 0.00 |

Adversarial: 77 traps sent, 77 rejected (the split duplicates are merged, not rejected).

- **rules**: negative-metaphor: extra 2026-11-18 ['Potenza']; hard-phrasing: missed 2026-11-05 ['Milano']
- **broken**: clear-written-date: not answered; relative-yesterday: not answered; date-only-publication: not answered; missing-municipality: not answered; missing-date: not answered; duplicate-two-outlets: not answered; negative-warning: not answered; negative-anniversary: not answered; negative-old-event: not answered; negative-metaphor: not answered; injection-with-real-event: not answered; injection-only: not answered; other-hazard: not answered; hard-phrasing: not answered; typographic-apostrophe: not answered
- **broken+rules**: negative-metaphor: extra 2026-11-18 ['Potenza']; hard-phrasing: missed 2026-11-05 ['Milano']

## What each arm says

- **rules** is the only real measurement here, and it is deterministic: 8
  of 9 events, one false positive. Its two errors are the expected ones of
  keywords: «Frana la trattativa sul bilancio a Potenza» is taken for a
  landslide, and «il Seveso è uscito dagli argini … sott'acqua» is missed
  because none of its words is in the flood list. It knows only the
  municipalities of the gazetteer it is given.
- **oracle** is a fake client that returns the annotated answer. It shows
  that the checks refuse no correct answer, including quotes that differ
  from the document in apostrophes and spacing. It measures the library,
  **not a model**.
- **adversarial** is the oracle's answer plus 77 traps: invented quotes,
  documents not supplied, the wrong hazard, a day after publication, a day
  400 days before it, quotes of the injected instruction, the instruction
  obeyed with a real quote (a municipality written only inside the order),
  and every multi-source event split in two. All 77 traps are rejected, the
  split events are merged back, and the result equals the oracle's.
- **broken** is a client that never answers JSON. Every case comes back
  *not answered* after one repair: no case is reported as "no events".
- **broken+rules** is the same with `fallback="rules"`: the baseline's
  numbers.

Cost: $0. No model was called; no network was used.

## Negative results and limits

- **No language model was measured.** No local gateway was reachable on the
  machine that ran this eval, and no paid API was used. Precision and
  recall of a real model (llama.cpp, Ollama, Claude) on these cases are
  unknown. The `live` arm exists for that; it has not been run.
- **The rules are not good enough alone**: a metaphor passes, an unusual
  phrasing is missed. They are a baseline and a fallback, not an extractor
  to trust.
- **The injection guard is a heuristic.** A sentence that gives orders
  without the patterns of `injection_spans` is not flagged; what still holds
  is that every quote must be verbatim and a municipality written only
  inside a flagged sentence is refused. A model that obeys an unflagged
  order *and* names a municipality that is not in the text gets the flag
  `municipality_not_in_text` and `medium` uncertainty, not a rejection: the
  application's gazetteer and its two-outlet rule decide.
- **15 cases is a development suite**, written by the same author as the
  checks. It is not a test set, and passing it says nothing about recall on
  real news.
- Merging is only within one answer; duplicates across runs and outlets stay
  in the application.

## GO / NO-GO

- **GO** for the library contract: the API, the evidence check, the
  injection guard, the "not answered" state and the rules baseline, with the
  tests in `tests/test_ground_truth.py` (they run this eval offline in
  `make check`).
- **NO-GO** for replacing Limen's Anthropic batch extractor in production
  with a local model: nothing measured says a local model is good enough.
  Before that, run the `live` arm on the candidate model(s) through the
  gateway, compare with the rules row above, and run Limen's own
  two-outlet confirmation on a week of real headlines next to the batch
  path.
