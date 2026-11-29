# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
