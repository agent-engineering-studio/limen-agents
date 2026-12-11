# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.10.0] - 2026-12-11

### Added

- `run_live(..., cases_per_suite=n)`: a pilot of n cases spread over each
  suite, the same subset for the model and its rules (`--cases` on the
  command line). Each suite's `run_arm` takes `cases`.
- A `BudgetExceededError` from the client stops the live check: no further
  call, `budget_exceeded=True`, and every verdict `None` (not measured).
- Without a probe and without `is_paid` (a run on a cloud model by choice)
  the G4 gate is left out instead of being `inconclusive`.

## [0.9.0] - 2026-12-11

### Added

- The live check of #24, `limen_agents.evals.live`: `run_live` runs the
  live arm of the four development suites on any `ChatClient`, next to
  their deterministic baselines, and returns a `LiveReport` with the gates
  G2 (one call against the rules on the reviewer, failure and knowledge
  suites; tool loop not measured on a JSON-only client), G3 (precision,
  recall, F1 of the extraction) and G4 (the probe, cloud egress), each
  `GO`, `NO-GO` or `inconclusive`, with preregistered `Thresholds`. An
  unreachable endpoint runs nothing and decides nothing; a suite whose
  calls raised is `inconclusive`, not `NO-GO`. `RecordingClient` keeps
  calls, errors, latencies and the model that answered.
  `make eval-live` / `python -m limen_agents.evals.live`.

### Changed

- The suites of #16-#19 moved from `evals/` (not shipped) into the package
  as `limen_agents.evals.{ground_truth,reviewer,failure,knowledge}`; the
  `make eval-*` targets and their offline arms are unchanged. The
  knowledge live arm no longer falls back to the rules, so it measures the
  model, and it now counts sealed text sent to a live model too.

## [0.8.0] - 2026-12-11

### Added

- The scientific reviewer (#18), in `limen_agents.reviewer`:
  - `ReportDigest` (metrics, conclusions, units, a temporal or regional
    split), `ReviewConfig`, `Finding`, `Critique` and `ScientificReview`.
  - `check_report`: the deterministic checklist. Codes `holdout_touched`,
    `leakage`, `split_missing`, `denominator_missing`, `base_rate_missing`,
    `unit_inconsistent`, `unsupported_number` (blocking by default),
    `coverage_missing`, `interval_missing`, `sample_too_small`. Each finding
    points at evidence ids (`metrics.<path>`, `claim:<id>`, `period.*`,
    `split.*`).
  - `review_report`: the rules, then optionally a model's typed critique
    through any `ChatClient` (JSON mode, one repair, then the rules alone).
    The verdict is the rules'. Model findings are `confirmed`, `advisory`
    (`overclaim`, `causal_claim`, `cherry_picking`, `other`) or kept apart as
    `unconfirmed`. A report touching the sealed period is `refused_holdout`
    and no model is called.
  - `parse_critique` and `CRITIQUE_SCHEMA`: no decision field, a `decision`
    key breaks the contract, decision language, unknown codes, unknown
    evidence and numbers of no metric are refused.
  - The eval in `evals/reviewer/` (`make eval-reviewer`, offline, $0): 18
    annotated cases, 4 transcribed from Limen's archived measurements; arms
    rules, oracle, adversarial, go-key, broken, and an opt-in live arm.
    Report in `docs/reviewer-eval.md`: no language model measured yet.

- Failure intelligence (#17), in `limen_agents.failure`:
  - `FailureDossier`, `Fact`, `Note` and `dossier_from_record`, which turns
    one record of Limen's `limen failure-report` JSON into facts with stable
    refs; `conflicts_of` finds the quantities different sources disagree on.
  - `analyse_failure` on any `ChatClient` (JSON mode, one repair; `None` or
    a failed model goes to `analyse_by_rules`, or `answered=False` with
    `fallback="none"`). `parse_analysis` checks every observation's relation
    on the fact's value (`relation_holds`), its numbers, verbatim quotes of
    notes outside injected sentences; every hypothesis's cause, allowlisted
    ablation, falsifier, numbers and wording (`causal_claims`).
  - `suggestions_of`: `AblationSuggestion` values with the evidence refs, no
    period and no parameter: the application's broker decides.
  - `evals/failure`: 10 reviewed synthetic dossiers, offline arms (rules,
    oracle, adversarial, broken, broken+rules) and an opt-in live arm;
    `make eval-failure`. The report is in `docs/failure-eval.md`.
- Knowledge drafts from published reports (#19), in `limen_agents.knowledge`:
  - `PublishedReport` (with `from_archive` for a `docs/misure` report and its
    provenance), `DraftScope`, `Statement`, `Citation`, `ChangeProposal`,
    `Conflict`, `Review` and `KnowledgeDraft`. A statement is a
    `measurement`, `negative_result`, `implemented` status or `hypothesis`.
  - `draft_knowledge` works on any `ChatClient`. It uses JSON mode, one
    repair, then `draft_by_rules` (the default) or *not answered*.
    `parse_draft` checks each statement: verbatim quotes, numbers in the
    quotes, references in the cited reports, lexical support, subject, the
    report kind each statement kind needs, superseded reports and
    one-sided conflicts. An application can add a `semantic` check.
  - `select_reports` excludes reports in the sealed holdout, reports dated
    after the draft and duplicate ids before the call; their text is never
    sent. `conflicts_of` and `missing_subjects` list disagreements and what is
    not measured.
  - `review` records a person's verdict and `render_markdown` gives the
    Italian draft, marked as a draft. Nothing is published or written.
  - `evals/knowledge`: 7 annotated cases, offline arms (rules, oracle,
    adversarial, broken, broken+rules) and an opt-in live arm;
    `make eval-knowledge`. The report is in `docs/knowledge-eval.md`.
- Ground-truth extraction from supplied documents (#16), in
  `limen_agents.ground_truth`:
  - `SourceDocument`, `EventCandidate`, `EvidenceSpan`, `Rejection` and
    `ExtractionResult`. A candidate carries hazard, day and its precision
    (`exact`, `relative`, `publication`, `unknown`), part of day, trigger,
    place, municipalities, region, sources, uncertainty, what is `missing`
    and `flags`.
  - `extract_candidates` works on any `ChatClient` (llama.cpp, Ollama,
    OpenAI-compatible gateway, Anthropic): JSON mode, one repair, then
    *not answered* or, with `fallback="rules"`, the rules. No web search, no
    URL is opened, no paid API is required.
  - `parse_candidates` checks the answer. Every quote must be in its
    document (`find_quote`). It refuses quotes of a sentence that reads as an
    instruction (`injection_spans`), municipalities written only there,
    another hazard, unsupplied documents, a day after publication or more
    than `max_age_days` before it, and inconsistent date precision. It
    merges the same event within one answer and raises the uncertainty when
    fields are missing.
  - `extract_by_rules`: the deterministic baseline (Italian keywords and
    dates, the application's gazetteer).
  - `ChatEventExtractor` in `limen_agents.chat`: `EventExtractor`'s
    `extract` and `confirm` on any chat client, with `documents_of` and
    `events_of` to go between headlines, candidates and `ExtractedEvent`.
    `EventExtractor` (Anthropic Message Batches) is unchanged.
  - `evals/ground_truth`: 15 annotated cases, offline arms (rules, oracle,
    adversarial, broken, broken+rules) and an opt-in live arm;
    `make eval-ground-truth`. The report, with what was not measured, is in
    `docs/ground-truth-eval.md`.

### Changed

- `HAZARD_NAME_IT` and `REGIONS` are defined in `limen_agents.ground_truth`.
  `limen_agents.chat.event_extractor` still exports them under the same
  names.

## [0.7.1] - 2026-12-06

### Changed

- `limen-core>=0.15,<0.18` (was `<0.17`), so Limen can take limen-core 0.17.0.
  `make check` passes against 0.17.0.

## [0.7.0] - 2026-12-06

### Added

- Research contracts and the supervisor (#14), in `limen_agents.research`:
  - `Scope`, `Hypothesis`, `Evidence`, `Proposal` and `ResearchPlan`, typed
    dataclasses with no Pydantic. `PLAN_SCHEMA` is the strict JSON schema the
    model is given.
  - `parse_plan` (the Supervisor, deterministic) refuses:
    - unknown keys, missing fields and non-finite numbers;
    - evidence the caller did not give;
    - kinds, regions, parameters or bounds outside the scope;
    - a period that touches the holdout;
    - too many proposals.
    It lists every violation.
  - `propose` (the Scientist) runs one call, the baseline, or the bounded
    read-only tool loop, in which a tool reply becomes evidence
    `tool:<name>:<n>`. It makes one repair, then returns the empty plan. A
    failed provider falls back and never goes to a second model.
  - `requests_of` (the Experiment role) produces `ExperimentRequest` values
    for the application's broker, which validates and enqueues. There is no
    enqueue tool. `check_tools` refuses tools that are not read-only and
    tools taking `url`, `sql`, `command`, `shell` or `path`.
- Local-only selection and capability checks for pretrained models (#15):
  - `LlmConfig(local_only=True)` never selects a cloud provider, even when
    every key is set. Autodetection goes to llama.cpp. `LocalOnlyError` is
    raised for an explicit Anthropic/OpenAI/Foundry provider, an Ollama Cloud
    key, or a gateway model routed to a paid API. There is no silent
    fallback to a cloud.
  - `ModelCandidate` and `check_candidate`: a catalogue entry for a
    pretrained model. It records source, pinned revision, runtime (llama.cpp,
    vLLM, Ollama), GGUF/safetensors, quantisation, weights licence, memory and
    context. A candidate is refused when it is unpinned, needs remote code,
    uses another weights format, has a licence not accepted, or does not fit
    the host. Nothing is downloaded.
  - `probe`: an opt-in, read-only probe of a model behind an
    OpenAI-compatible gateway. It sends two synthetic prompts and reports
    JSON-mode validity and correctness, tool calling, latency, tokens, the
    model that answered, and invalid outputs. A timeout, an HTTP error or a
    malformed body is recorded, never raised.
  - `json_with_repair`: JSON mode, one repair that carries the parse error,
    then the caller's deterministic fallback. A failed call (timeout, budget,
    HTTP) goes straight to the fallback.

## [0.6.5] - 2026-12-03

### Changed

- `limen-core>=0.15,<0.17` (was `<0.16`), so Limen can take limen-core
  0.16.0. Nothing read here changed: `evidence` (`gather_report`, `render`,
  the plans) and the breakdown models only gained optional fields.

## [0.6.4] - 2026-12-03

### Added

- The risk analyst says what it did not read. Its evidence may be a
  `limen_core.evidence.Gathered` (from `gather_report`), or a callable that
  returns one: the readings that failed are listed in the message as
  `NOT READ` with why (timeout, failed, not configured, budget spent), so the
  model does not take a silent source for one that found nothing.
  `analyst_message`, `tool_message` and `ungrounded_numbers` take `missing`;
  `AnalystRun.missing` keeps them. A plain list of evidence works as before.

### Changed

- `limen-core>=0.15,<0.16` (was `>=0.12`): `Gathered` and `MissingReading`
  arrived in 0.15.

## [0.6.3] - 2026-12-03

### Changed

- `limen-core` `>=0.12,<0.16` (was `<0.14`), in the base dependencies and in
  the `mcp` and `chat` extras, so Limen can take limen-core 0.15.0. From 0.14
  the `evidence` plan for `landslide` and `flood` also asks `model_rain`
  (ICON-2I, the rain to come) and `land_cover`; `gather`, `render` and the
  breakdown models read here are unchanged.

### Fixed

- The MCP server test faked every library but icon2i and imageserver-export,
  so with limen-core 0.14+ it downloaded a real ICON-2I run (about 80 MB).
  Both are faked now.

## [0.6.2] - 2026-12-03

### Changed

- `limen-core>=0.12,<0.14` (was `>=0.10,<0.12`), so Limen can take
  limen-core 0.13 and with it glofas-ewds 0.6. Since 0.12 the rain check
  (`limen_core.rain_grounding.check_rain_text`) is the shared checker of
  limen-common: its `Misquote` gives the number as `said` (was `text`), which
  the briefing now logs. A date such as «10.10.26» no longer makes the check
  fail: «10.10» is logged as a number not in the facts. Still a warning,
  never a change to the text.

## [0.6.1] - 2026-12-03

### Changed

- Locked `limen-core` 0.11.1 (was 0.11.0), which brings `dpc-radar[facts]`
  0.8.0 with the `evidence` extra; nothing limen-agents uses changed.
- `publiccode.yml` gives the current version (it still said 0.5.0).

## [0.6.0] - 2026-11-30

The analyst may choose its readings (Limen #781, phase 2). Off by default:
with `use_tools=False` the analysis is the one of 0.5.0, call for call.

### Added

- Tool calling where the provider has it, as a separate optional protocol:
  `ToolChatClient.chat_with_tools(messages, tools, *, max_tokens=None,
  tool_choice="auto"|"none", response_format=...) -> ToolTurn`, with the
  types `ToolSpec`, `ToolCall`, `ToolTurn`, `ToolResult`, `ToolResults` and
  `ToolMessage` (`limen_agents.llm.base`). `AnthropicChatClient` implements
  it with Messages `tool_use`/`tool_result` (Claude's turn, thinking blocks
  included, goes back unchanged; Claude on Foundry too), `OpenAIChatClient`
  with chat completions `tools`/`tool_calls` (Azure OpenAI on Foundry too).
  Both check the budget before the call and record the tokens after it, as
  `chat` does. llama.cpp, Ollama and `StubChatClient` do not implement it;
  `StubToolChatClient` does, for tests.
- `limen_agents.llm.tool_loop.run_tool_loop`: a bounded loop over read-only
  tools (`LoopTool`, `ToolReply`). `ToolLoopLimits` defaults: 3 rounds that
  may call tools plus one final call without them, 8 tool calls in all,
  20 s per call, 120 s in all, 4000 characters per answer. Each answer goes
  back in a `<tool_result>` block that says it is data, not instructions,
  with its source and attribution; a failing, slow, unknown or badly called
  tool is a tool error for the model, never a crash. A failed model call,
  the budget, the total timeout, a cut answer or tools asked in the last
  round raise `ToolLoopError` with the calls already run. A tool that is not
  `read_only` is refused. Error texts are cut and stripped of anything that
  looks like a key (`redact`).
- `limen_agents.evidence_tools`: the twelve readings of
  `limen_core.evidence` as tools (`READING_TOOLS`, `EvidenceToolbox`,
  `evidence_tools`), each with a JSON Schema and the MCP tools' checks:
  degrees in range, radii up to 50 km (`MAX_RADIUS_KM`), `landslides_near`
  up to 5 km, `window_days` 60 to 730, an `EMSR` code, boxes up to 5 degrees
  a side, unknown arguments refused. A point more than 50 km from the cells
  is refused (`max_distance_km`). Each call runs `read_one` and keeps the
  `Evidence` it read. `DEFAULT_TOOLS` gives the tools of each hazard.
- `RiskAnalystAgent(client, *, use_tools=False, tool_limits=None,
  tools=None, clients=None, max_cells=3, max_distance_km=50,
  max_tokens=None)`. With `use_tools` and a `ToolChatClient`, `analyse(...,
  cells=..., at=..., bbox=...)` lets the model read around the top cells,
  then gives the same `RiskAnalysis`. Without a tool client, without cells
  or box, or when the loop fails, times out or ends without valid JSON, it
  takes the 0.5.0 path with the evidence given plus what the tools read.
  `evidence` may also be a coroutine function, called only on that path.
  `analyse_traced` returns an `AnalystRun`: the analysis, the path, the
  evidence it may quote, the calls, the reason of a fallback, and the
  `ungrounded_numbers` against what was really read.
- The prompt `risk_analyst.strumenti.it.md`, appended to the hazard's prompt
  on the tool path only. The other prompts are unchanged, byte for byte.

### Changed

- `limen-core>=0.10,<0.12` (the dependency and the `mcp` and `chat` extras),
  so an application may use limen-core 0.11.

## [0.5.0] - 2026-11-29

### Added

- Three MCP tools over the readings of limen-core 0.10.0, read-only:
  - `ground_motion_before(lon, lat, day, window_days=180, component="U")`:
    the EGMS series of the 1 km cell around a point before a day
    (`velocity_before`, `velocity_long`, `change`, `change_z`,
    `share_changed`, the counts, `reasons` and limen-core's `note`), read
    offline from the tile's table on disk. Without the table the error gives
    the `egms init ... --keep csv` command. `window_days` is between 60 and
    730 (`MOTION_WINDOW_RANGE`); the other minimums stay limen-core's.
  - `flood_activation_summary(code, hazard="flood")`: one Copernicus EMS
    activation, per product and per area of interest.
  - `flood_water(code, lon, lat, radius_km=3)`: the water one activation
    observed within `radius_km` (at most 50) of a point.
- `READING_RULES`, appended to the default instructions: the motion before a
  day is a description, never an alert or a prediction; `null` is not
  measured; the EMS water share is of the observed part of the place, from
  the first-issue products only; never invent an activation code; quote the
  attribution.
- An answer of the new tools carries its `attribution` (added from
  limen-core's reading when the library's answer has none).

### Changed

- `limen-core~=0.10.0` (the dependency, and the `mcp` and `chat` extras).
- The `flood_activations` description says its codes feed the two new EMS
  tools.

## [0.4.0] - 2026-11-29

### Added

- `limen_agents.chat`, the chat agents moved from Limen
  (`limen.agents.chat_agents`), with the same prompts byte for byte, the same
  checks, fallbacks and log events: `BriefingAgent`, `RiskAnalystAgent`,
  `StoryTranslator`, `FaithfulnessReviewer`, `EventExtractor` and
  `rephrase_data_quality`. The prompts ship as package data in
  `limen_agents.chat.prompts`; `limen_agents.chat.registry` gives
  `PROMPT_PACKAGE`, `prompt_file`, `has_narrative` and `read_prompt`.
- `limen_agents.grounding`, the KG grounding moved from Limen
  (`limen.agents.grounding` and `limen.knowledge.schema`): `KgClient`,
  `GroundingService`, `format_citations`, `without_citations` and the
  sidecar payloads.
- The `chat` extra (`structlog`, `limen-core[idrogeo]~=0.9.0`). The reviewer
  and the extractor also need `providers`.
- The agent eval, ported from ispra-idrogeo (removed there in 0.17.0 with
  its MCP server): `evals/`, not shipped in the package. 31 questions on the
  ISPRA data, the truth recomputed live on every run, graded on correctness,
  citation of ISPRA and use of the number check. Claude answers through
  `create_server(extra_tools=...)`, with the readings of
  `ispra_idrogeo.facts` added as thin tools inside `evals/`. `make eval`
  runs it live (paid; the key only from `ANTHROPIC_API_KEY`; models
  `claude-sonnet-5-5` by default, or `claude-opus-5-5`); `make eval-dry`
  runs it offline with an oracle and fixture truths, and CI runs that.

### Changed

- The application's pieces are parameters, so nothing imports Limen:
  `KgClient` takes its settings as keyword arguments and an optional
  `httpx.AsyncClient`; `GroundingService` takes a `Cache` (`get_json`,
  `set_json`) and its settings; `EventExtractor` reads any `Headline`
  (`titolo`, `testata`, `url`, `pubblicato`); `BriefingAgent` takes
  `region_code`, with Limen's regional AOI ids as the default.
- The IFFI reliability and the grounding of IdroGEO and rain numbers come from
  limen-core 0.9 (`limen_core.iffi`, `limen_core.idrogeo_grounding`,
  `limen_core.rain_grounding`): limen-agents imports no open-data library.
- limen-core `~=0.9.0`, also in the `mcp` extra.
- Public names in English (for example `TraduttoreRacconti.traduci` is
  `StoryTranslator.translate`). The JSON fields the models return and Limen
  stores keep their names (`Translation.testo`, `Verdict.fedele`,
  `ExtractedEvent.giorno`, `RiskAnalysis.driver`, …), and so do the prompt
  files and the log events.

## [0.3.0] - 2026-11-29

### Added

- `choose(config, *, sdk_available=None, on_event=None)` names the provider a
  `LlmConfig` selects, without building it: the same order and checks as
  `resolve`.
- `resolve(..., builders=...)`: a mapping from provider to a function of the
  `LlmConfig` that builds the factory. A provider named there is built by the
  application, with its own factories; the others by `build`. `resolve` also
  takes `sdk_available` and `on_event`, passed to `choose`.
- `on_event(event, provider)` receives each decision (`llm.resolver.explicit`,
  `llm.resolver.autodetect`, `llm.resolver.sdk_missing`,
  `llm.resolver.fallback`) in place of the module's logger.
- `MissingCredentialsError`, a `LlmFactoryError` with `provider` and `missing`,
  raised when an explicit provider has no credentials, so an application can
  reword it.

### Changed

- The resolver now logs `llm.resolver.autodetect` when a key selects its
  provider.

### Compatibility

- Calls written for 0.2 work unchanged: the new arguments are keywords with
  defaults, and the error messages are the same.

## [0.2.0] - 2026-11-29

### Added

- Three MCP tools, read-only, on the readings of limen-core 0.8:
  - `river_discharge(lon, lat, within_km=10)`: GloFAS discharge of the
    place stored nearest a point (glofas-ewds);
  - `flood_activations(country="Italy", days=30, until=None, limit=5,
    categories=None)`: Copernicus EMS Rapid Mapping activations
    (copernicus-ems; Flood and Storm by default);
  - `ground_motion(lon, lat, component="U", release=None)`: EGMS velocity
    of the 100 m cell at a point (egms-client).
- `default_instructions()` adds the `ANSWER_RULES` of glofas-ewds,
  copernicus-ems and egms-client; `HEADER` names the three sources.
- The errors of the three libraries, and limen-core's
  `SourceNotConfiguredError` (no EGMS key, an empty GloFAS store), are a
  `ToolError` with the source's message, not a crash.

### Changed

- Requires `limen-core~=0.8.0` (the `mcp` extra: `limen-core[evidence]~=0.8.0`).
  The `evidence` tool now also reads `river_discharge` and
  `flood_activations` for a flood, and `ground_motion` for a landslide.

### Compatibility

- limen-agents 0.2 needs limen-core 0.8; limen-agents 0.1 stays on
  limen-core 0.7. The existing tools and `create_server` are unchanged.
- `ground_motion` needs a CLMS service key on the server, in
  `EGMS_SERVICE_KEY` (its JSON) or `EGMS_SERVICE_KEY_FILE` (its path).

## [0.1.1] - 2026-11-29

### Added

- `create_server` takes:
  - `instructions`, to replace the default ones;
  - `evidence_tools=False`, for a server with only the application's tools, which opens no library client;
  - `extensions`, MCP extensions (SEP-2133) such as new request methods;
  - `title`.
- `Tool(fn, name=, annotations=)` and `WRITES`: an application tool can have its own name and say that it writes. A bare function stays read-only.
- `build` and `resolve` take `budgets`, a budget per provider. A provider not named gets `budget`.

### Changed

- `instructions()` is now `default_instructions()`. The old name still works.

### Fixed

- No `repr` shows an API key: the key fields of the factories, the clients and `LlmConfig` are left out of it.

## [0.1.0] - 2026-11-29

### Added

- `limen_agents.llm` contains the LLM providers behind one `ChatClient` Protocol:
  - Anthropic, OpenAI, Microsoft Foundry, Ollama and llama.cpp (llama-swap, LiteLLM gateway);
  - `resolve(LlmConfig)` with the order Limen uses;
  - the stub client for tests.

  The code is moved from Limen's `agents/llm_factory`, with the settings passed
  as a plain `LlmConfig`.
- `limen_agents.llm.budget` adds a spending cap through the `Budget` Protocol:
  - `MonthlyBudget` reads the spend from a `SpendStore` that the application
    provides, and closes when the spend cannot be read;
  - `NoBudget` is the cap-free default.
- `limen_agents.checks` holds the deterministic faithfulness checks:
  - `unknown_numbers(text, source)`;
  - the rules of a briefing (`evaluate_briefing`).

  They come from Limen's `briefing_eval`.
- `limen_agents.mcp_server` is the one MCP server of the project (`limen-agents-mcp`).
  The libraries no longer have servers; this one reads them through
  `limen_core.evidence`. Its tools:
  - `rain_at`, `storms_now`, `landslides_near`, `earthquakes_near`,
    `fire_danger` and `fires_in_area`;
  - `evidence` for a hazard on some places;
  - `check_numbers`.

  An application adds its own tools with `extra_tools`. The model's
  instructions join the `ANSWER_RULES` of every library.
- `limen_agents.a2a` serves Limen as an A2A agent (`limen-agents-a2a`): the agent card
  and JSON-RPC `SendMessage` (protocol 1.0). Any answer function can be plugged
  in. The default answer returns the evidence of a JSON request, with no model.
