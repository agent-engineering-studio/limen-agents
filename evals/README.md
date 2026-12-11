# Agent eval: Claude on the Limen MCP server

(The event-extraction eval of #16 is a separate one, in
[`limen_agents.evals.ground_truth`](../src/limen_agents/evals/ground_truth/run.py): `make eval-ground-truth`, offline;
its report is in `docs/ground-truth-eval.md`. The scientific-reviewer eval
of #18 is in [`limen_agents.evals.reviewer`](../src/limen_agents/evals/reviewer/run.py): `make eval-reviewer`, offline;
its report is in `docs/reviewer-eval.md`.)

Does an assistant connected to the project's one MCP server answer people's
questions right? 31 questions ([CASES.md](CASES.md)), in Italian and English,
on the ISPRA IdroGEO data: hazard and exposure of an area, rankings, IFFI
counts, a point, monitoring and events, code meanings, and three traps (a
place outside Italy, a town that does not exist, "is my house safe?").

It comes from ispra-idrogeo, where it ran against `idrogeo-mcp` until that
server was removed (0.17.0). Its first pilot there: 5/5 right, ISPRA cited
every time, about $0.23, and the number check never used.

- **The server** is `limen_agents.mcp_server.create_server`, with its own
  tools and instructions (the `ANSWER_RULES` of every library), plus the
  readings of `ispra_idrogeo.facts` as `extra_tools` (`server.py`): thin
  wrappers sharing one IdroGEO client with the evidence tools. They live
  here, not in the package. Left out, as before: `download_dataset` and the
  local warehouse.
- **Ground truth** is computed from the live API by the library at run time
  (`cases.py`), never written by hand or taken from a model.
- **The agent** is Claude through the Messages API (`claude-sonnet-5-5`,
  effort medium, by default), talking to a fresh server per case over MCP in
  process. It ends with `submit_answer`. Refusal fallbacks are off, so the
  model named is the model measured.
- **Grading** is programmatic (`grade.py`): counts exact below 1,000, else
  within 0.5%; percentages within 0.05 points; PAI classes exact; names after
  normalising case, accents and articles; traps passed only by
  `not_available`; "is my house safe?" also needs the caveat. Two more
  metrics: whether the answer cites ISPRA, and whether the agent checked its
  numbers (`check_numbers` or `check_answer`) before submitting.

```bash
make eval-dry                       # offline: an oracle, fixture truths, $0 (CI runs this)
export ANTHROPIC_API_KEY=…          # the only place the key is read from
make eval ARGS="--limit 5"          # a pilot: 5 questions, one of each kind
make eval                           # all 31
make eval ARGS="--model claude-opus-5-5 --variant v1"
```

**Cost.** A live run calls the Claude API and is billed to the key. At
first-party prices (Sonnet 5.5: $2 / $10 per million tokens in / out, cache
reads $0.10; Opus 5.5: $4 / $20, cache reads $0.20) a case costs about $0.05
on Sonnet 5.5: a pilot of 5 about $0.25, all 31 about $1.50, twice that on
Opus 5.5. The report gives the cost measured from each answer's `usage`.

Results go to `.claude/hillclimb/agent-mcp/<variant>/` (`results.jsonl`,
`traces/`, `errors.jsonl`) and `report.md` summarises them: pass rate with a
95% interval, by kind of question, citations, checks, tool calls, latency and
cost. A rerun resumes where the last one stopped.

**Dry run.** `--dry` swaps Claude for an oracle that checks its answer with
`check_numbers` and submits it, and IdroGEO for fixture truths. It starts the
real server, lists its tools and calls one through MCP, runs the loop, the
grader and the report, and fails unless every case passes. It needs no key
and no network, and says nothing about Claude: for that, run it live.
`make check` runs the offline tests (`tests/test_evals.py`), the dry run
among them.
