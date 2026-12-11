# limen-agents

The AI module of [Limen](https://github.com/agent-engineering-studio/limen), an open early-warning system for landslides, floods and wildfires in Italy. It contains:
- the language model providers behind one interface, with a spending cap;
- the checks that keep a model's numbers honest;
- **the chat agents** that put Limen's assessments into words, with the KG grounding of their citations;
- **the one MCP server of the project**;
- Limen as an **A2A agent**.

```bash
pip install "limen-agents[mcp]"        # the MCP server over the open-data libraries
pip install "limen-agents[a2a]"        # the A2A agent
pip install "limen-agents[providers]"  # the Anthropic and OpenAI SDKs
pip install "limen-agents[chat]"       # the chat agents and the KG grounding
```

Python 3.12+. Apache-2.0.

## Where it sits

The project is split by job:

- **The open-data libraries** handle data and nothing else, and none of them has a server of its own. They are dpc-radar, rainfall-thresholds, ispra-idrogeo, ingv-shakemap, glofas-ewds, fwi-chain, effis-client, firms-client, copernicus-ems, egms-client and imageserver-export.
- **[limen-core](https://github.com/agent-engineering-studio/limen-core)** joins the libraries: scoring, verification, the evidence of a cell. It is the only package that reaches them.
- **[limen-ml](https://github.com/agent-engineering-studio/limen-ml)** trains and serves the models.
- **limen-agents** (this package) is where a language model enters: providers, budget, checks, the chat agents, and the servers for assistants and agents.
- **Limen** is the application: the database, the scheduler, the API, the alerts and the page. It uses limen-core and limen-agents.

## The chat agents

`limen_agents.chat` holds the agents that put the deterministic engine's output into words. None of them is authoritative: they reformulate, never change a score, and each has a deterministic fallback. Their Italian prompts ship in the package (`limen_agents.chat.prompts`); a hazard gets a narrative by dropping `briefing.<hazard>.it.md` and `risk_analyst.<hazard>.it.md` there (`has_narrative`, `prompt_file`).

- `RiskAnalystAgent(client).analyse(assessment, evidence=())`: a `RiskAnalysis` JSON (or, with `use_tools=True`, one whose readings the model chose: below), with one repair retry and a neutral fallback; `ungrounded_numbers` lists the numbers of its anomalies that are neither in the summary nor in the `limen_core.evidence` it was given.
- `BriefingAgent(client, grounding=None, region_code=region_code).brief(assessment, analysis)`: the Italian story, 220 to 400 words, or `deterministic_briefing` when the model fails. Its rain numbers are checked against the rain event (`limen_core.rain_grounding`) and, for landslides, its IFFI numbers against the reliability of the inventory in the region (`limen_core.iffi`, `limen_core.idrogeo_grounding`): a number not found becomes a warning, the text is not changed.
- `StoryTranslator(client).translate(text, anomalies)`: the English version, accepted only with exactly the same numbers.
- `rephrase_data_quality(client, lines)`: the nightly data-quality lines as a paragraph, dropped if it adds a number.
- `FaithfulnessReviewer` and `EventExtractor`: a second model judging a story against its data, and the events the press headlines tell, both on Anthropic Message Batches (they also need `providers`). `ChatEventExtractor` has `EventExtractor`'s `extract` and `confirm` on any `ChatClient` (a local model, no paid API), through the ground-truth extraction below.

### The analyst that chooses its readings

Off by default. With `use_tools=True` and a client that can call tools (Anthropic, OpenAI, Azure OpenAI, Claude on Foundry), the analyst lets the model read the open-data sources around the top cells itself, then answers with the same `RiskAnalysis`:

```python
from limen_core.evidence import Cell, gather, plan
from limen_agents.chat import RiskAnalystAgent
from limen_agents.llm import ToolLoopLimits

analyst = RiskAnalystAgent(
    factory.create("RiskAnalyst"),
    use_tools=True,  # default False: the analysis of 0.5.0, call for call
    tool_limits=ToolLoopLimits(max_rounds=3, max_tool_calls=8, total_timeout_s=120),
)
cells = [Cell(c.cell_id, *centroids[c.cell_id]) for c in assessment.top_cells]


async def phase_one():  # read only if the tool path does not answer
    return await gather(plan("landslide", cells, at=assessment.valuation_time, bbox=bbox))


run = await analyst.analyse_traced(
    assessment, phase_one, cells=cells, at=assessment.valuation_time, bbox=bbox
)
print(run.path, run.analysis, run.ungrounded, run.fallback_reason)
```

- **The tools** are the readings of `limen_core.evidence` (`limen_agents.evidence_tools`), read-only, with the MCP tools' checks (degrees in range, radii up to 50 km, an `EMSR` code), and no point farther than 50 km from the cells. Each hazard has its own (`DEFAULT_TOOLS`; `tools=` changes them).
- **The loop** (`run_tool_loop`) is bounded: rounds, calls, a timeout per call and one in all, and the budget is checked before every model call. Tool answers go back as data, not instructions, with their attribution; a tool error goes back to the model.
- **The fallback.** A provider without tools (llama.cpp, Ollama, the stub), no centroids, a failed or slow loop, or an answer that is not valid JSON: the analyst takes the evidence path, with the evidence given and what the tools read. `run.fallback_reason` says why.
- **The numbers** of the anomalies are checked against the summary and the evidence really read (`run.ungrounded`).

`ToolChatClient` and `run_tool_loop` are in `limen_agents.llm` for any other agent.

They take a `ChatClient` from `limen_agents.llm` and log with structlog; the event names (`llm.fallback`, `briefing.length`, `traduzione.numeri_diversi`, …) are the ones Limen's dashboards read.

The application's pieces are passed in. This is how Limen wires them:

```python
from limen_agents.chat import BriefingAgent, EventExtractor
from limen_agents.grounding import GroundingService, KgClient

kg = KgClient(
    base_url=settings.kg.base_url,
    thread_id=settings.kg.thread_id,
    timeout_seconds=settings.kg.timeout_seconds,
    api_token=settings.kg.api_token,  # a SecretStr, never in a repr
    enabled=settings.kg.enabled,
    http_client=await SharedHttpClient.get(),  # optional: Limen's pooled client
)
grounding = GroundingService(
    client=kg,
    cache=postgres_cache,  # anything with get_json / set_json(…, ttl_seconds=)
    enabled=settings.kg.enabled,
    timeout_seconds=settings.kg.timeout_seconds,
    cache_ttl_seconds=settings.kg.cache_ttl_seconds,
    top_k=settings.kg.top_k,
)
briefer = BriefingAgent(factory.create("Briefing"), grounding=grounding)

extractor = EventExtractor(api_key=key, model=model, max_wait_s=3600)
events = await extractor.extract({HazardType.LANDSLIDE: titoli})  # Limen's `Titolo` is a `Headline`
```

- **The KG client** takes its settings as arguments; without `http_client` it opens its own and `aclose()` (or `async with`) closes it.
- **The cache** is a `Cache` protocol of two methods, `get_json(key)` and `set_json(key, value, *, ttl_seconds)`: Limen passes its Postgres `app_cache`.
- **The headlines** are a `Headline` protocol (`titolo`, `testata`, `url`, `pubblicato`): a frozen dataclass with those fields fits.
- **The regions**: the IFFI note of a landslide story needs the ISTAT code of the AOI's region. The default reads Limen's regional AOI ids (`it-puglia` → 16, `ITALIAN_REGION_CODES`); an application with other ids passes `region_code=`.

`limen_agents.grounding.schema` holds the payloads of the KG sidecar (`GroundingQuery`, `GroundingResult`, `Passage`, `IngestDocument`, `IngestRequest`), and `format_citations` the «Fonti» block appended to the story.

## The MCP server

```bash
limen-agents-mcp                 # standard input and output
limen-agents-mcp --http          # Streamable HTTP on 127.0.0.1:8790
claude mcp add limen -- uvx --from "limen-agents[mcp]" limen-agents-mcp
```

Each tool reads a library through `limen_core.evidence`:
- `rain_at` and `storms_now`: radar rain and storms in progress (DPC);
- `landslides_near`: landslides of the IFFI inventory (ISPRA);
- `earthquakes_near`: earthquakes and the ground shaking they caused (INGV ShakeMap);
- `fire_danger`: fire danger (EFFIS);
- `fires_in_area`: fires seen from space (NASA FIRMS);
- `river_discharge`: the GloFAS river discharge and forecast peak of the place stored nearest a point (glofas-ewds; reads the store filled beforehand with `glofas-ewds`, no key);
- `flood_activations`: the Copernicus EMS Rapid Mapping activations of a country over the last days, each with its code (copernicus-ems; public, no key);
- `flood_activation_summary(code, hazard="flood")`: what one activation observed, per product and per area of interest (copernicus-ems; public, no key);
- `flood_water(code, lon, lat, radius_km=3)`: the water one activation observed within `radius_km` (at most 50) of a point, with the share of the *observed* part of the circle, from the first-issue products only (copernicus-ems; public, no key);
- `ground_motion`: the EGMS ground velocity at a point (egms-client; needs a CLMS service key in `EGMS_SERVICE_KEY` or `EGMS_SERVICE_KEY_FILE`, read from the environment only);
- `ground_motion_before(lon, lat, day, window_days=180, component="U")`: how the ground of the 1 km cell around a point moved before a day, from the EGMS time series: the velocity of the window before the day against the longer one, their change and the share of points that changed. A description, not an alert; `null` is not measured. Offline, from the tile's table fetched once with `egms init --tile … --component U --keep tiff --keep csv` (about 250 MB, in `EGMS_DATA_DIR`, else `$DATA_ROOT/egms-client`, else `~/.cache/egms-client`); no key at read time;
- `evidence`: every reading a Limen analyst gets for a hazard on some places;
- `check_numbers`: the numbers of a text that are not in the results.

The instructions the model receives are the `ANSWER_RULES` of each library, joined, and the rules of the tools that read one thing by name (`READING_RULES`). Every number must come from a result; `null` means not measured, never zero; nothing here is an alert: `ground_motion_before` is a description of the past, never a warning or a prediction; the water share of `flood_water` is of the observed part of the place, from the first-issue products; every answer is quoted with its attribution.

An application adds its own tools. Limen adds its assessments and alerts this way:

```python
from limen_agents.mcp_server import create_server


async def assessment(aoi: str) -> dict:
    """The latest assessment of an area."""
    ...


server = create_server(extra_tools=[assessment])
```

A tool that writes says so, and can keep the name its clients know:

```python
from limen_agents.mcp_server import WRITES, Tool


async def run_monitor(aoi: str) -> dict:
    """Run the monitoring once (it writes)."""
    ...


server = create_server(
    extra_tools=[assessment, Tool(run_monitor, name="tool_run_monitor", annotations=WRITES)],
    instructions="The application's own rules.",
    evidence_tools=False,  # only the application's tools, no library client opened
    extensions=[],  # MCP extensions (SEP-2133), for new request methods
)
```

## The A2A agent

```bash
limen-agents-a2a                 # http://127.0.0.1:8791, card at /.well-known/agent-card.json
```

Other agents find Limen through its card and send it messages over JSON-RPC (`SendMessage`, A2A protocol 1.0).

By default the agent needs no model. It takes a JSON request and answers with what the sources say, as data:

```json
{"hazard": "landslide", "cells": [{"id": "a", "lon": 16.05, "lat": 38.91}]}
```

An application plugs in its own answer, one with a model behind it, as a function from text to text: `create_app(answer)`.

## Language models

```python
from limen_agents.llm import ChatMessage, LlmConfig, resolve

factory = resolve(LlmConfig(anthropic_api_key="..."))
client = factory.create("Briefing")
text = await client.chat([ChatMessage("user", "...")])
```

`resolve` follows Limen's order:
1. an Anthropic key, if the SDK is installed;
2. an OpenAI key;
3. Microsoft Foundry;
4. llama.cpp, the self-hosted fallback.

Ollama is chosen only explicitly. `choose(config)` gives the decision alone. An application with its own factories keeps the decision and builds the provider itself:

```python
factory = resolve(config, builders={"anthropic": my_anthropic, "llamacpp": my_llamacpp})
```

Each builder gets the `LlmConfig`; a provider not named there gets the library's factory. `on_event` receives the decisions in place of the module's logger, and an explicit provider without credentials raises `MissingCredentialsError`, whose `provider` lets the application word the error for its operators. A `MonthlyBudget` over a store you provide caps the paid models; when the spend cannot be read, it lets no call through.

## Ground-truth extraction

`limen_agents.ground_truth` turns documents the application supplies (articles, headlines, bulletins) into event candidates: hazard, day with its precision (`exact`, `relative`, `publication`, `unknown`), part of day, trigger, place, municipalities, region, uncertainty, and the evidence. It is **extraction, not verification**: it never searches the web, never opens a URL, and never says an event is true. Deduplication across runs and the independent sources stay in the application.

```python
from limen_agents.ground_truth import SourceDocument, extract_candidates, extract_by_rules

docs = [SourceDocument("a", "Quotidiano", text, published)]  # url= is metadata, never fetched
result = await extract_candidates(
    client, docs, HazardType.LANDSLIDE, fallback="rules", gazetteer=comuni
)
for c in result.candidates:
    print(c.day, c.date_precision, c.municipalities, c.uncertainty, c.missing, c.flags)
    print([(e.document, e.quote, e.start, e.end) for e in c.evidence])
```

- **Any `ChatClient`**, JSON mode, one repair. `extract_by_rules` is the deterministic baseline; `fallback="rules"` uses it when the model does not answer.
- **Every quote is checked** against the text that was sent (`find_quote`: spacing, case and quote marks aside). A candidate with one invented quote, a document not supplied, another hazard, a day after publication or more than `max_age_days` before it is rejected, and `result.rejected` says why.
- **Document text is data**: it goes as a JSON string, and a sentence that reads as an instruction (`injection_spans`) cannot be quoted; a municipality written only there is refused.
- **Absence is not a negative**: `result.answered` is `False` when nothing valid came back. An answered, empty result says the documents tell no new event, not that none happened.

The eval on 15 annotated cases (`make eval-ground-truth`, offline, $0) and its honest limits are in [docs/ground-truth-eval.md](docs/ground-truth-eval.md): no language model has been measured yet.

## Scientific reviewer

`limen_agents.reviewer` reviews a **development-only** measurement report before anyone reads its numbers. It does not decide: the verdict comes from deterministic rules, and a model, if one is given, can only add findings next to them.

```python
from limen_agents.reviewer import Period, ReportDigest, ReviewConfig, review_report

digest = ReportDigest(
    "run-42",
    "benchmark",
    metrics={
        "test": {
            "recall": 0.62,
            "events": 48,
            "load": 0.1,
            "interval": {"low": 0.48, "high": 0.75},
            "not_measured": 0.03,
        }
    },
    claims={"c1": "Recall del 62% a carico del 10%."},
    units={"load": "share"},
    calibration=Period(date(2019, 1, 1), date(2019, 12, 31)),
    test=Period(date(2024, 1, 1), date(2024, 12, 31)),
    chooses=True,
)
review = await review_report(digest, client, config=ReviewConfig(sealed=sealed_period))
review.verdict  # "ok" | "warnings" | "blocking_failures" | "refused_holdout": the rules'
review.rule_findings  # codes, evidence ids (metrics.test.recall, claim:c1, period.test)
review.model_findings  # the model's, "confirmed" by a rule or "advisory"; never in the verdict
```

- **Rules first, always** (`check_report`, pure): split declared (temporal or by regions), no leakage between calibration and test, the sealed period untouched, a denominator for every rate, a base rate next to a hit rate, units, numbers in the conclusions that are in the metrics, coverage, intervals, sample size. The key lists are in `ReviewConfig` (defaults follow Limen's lab checklist).
- **The model cannot grant GO.** Its answer follows `CRITIQUE_SCHEMA`: findings with a closed set of codes, each citing evidence ids of the report. A `decision` key breaks the contract; a finding that states GO, NO-GO or a promotion, cites evidence the report does not have, or quotes a number of no metric is rejected. A rule code the rules did not find is kept apart as `unconfirmed`.
- **No holdout access.** A report whose split touches the sealed period is `refused_holdout`, and no model is called. The reviewer gets the sealed period's dates, never its data.
- **Any `ChatClient`**, JSON mode, one repair, then the rules alone (`fell_back`).

The eval on 18 annotated cases, 4 of them transcribed from Limen's archived measurements (`make eval-reviewer`, offline, $0), and its honest limits are in [docs/reviewer-eval.md](docs/reviewer-eval.md): the rules find every error a rule can see and none of the four only a reader sees; no language model has been measured yet.
## Failure intelligence

`limen_agents.failure` asks a model *why a forecast may have failed* and keeps only what a deterministic check accepts. The application diagnoses each failure first (in Limen, `limen failure-report`: one cause per missed event or alert without event, from the saved breakdown) and hands the record over as a `FailureDossier`: facts with stable refs (`F1:gap`, `F1:evidence.decomposition.signals.innesco`), and notes of free text from other sources.

```python
from limen_agents.failure import FailureScope, RuleAction, analyse_failure, dossier_from_record, suggestions_of

scope = FailureScope(
    causes=frozenset(CAUSES),                               # the application's vocabulary
    ablations={"backtest_alert_moderate": "backtest with Moderate as the alert class", ...},
    rules={"trigger_below_threshold": RuleAction("backtest_alert_moderate", statement, falsified_if)},
)
dossier = dossier_from_record(record, extra_facts=gauge_facts, notes=press_notes)
analysis = await analyse_failure(client, dossier, scope)    # client=None: the rules only
for s in suggestions_of(analysis):
    print(s.kind, s.hypothesis, s.evidence, s.falsified_if, s.flags)
```

- **Observations and hypotheses are apart.** An observation states what one fact says as a typed relation (`lt`, `eq`, `missing`, `is_true`, `says` for a verbatim quote of a note), and the relation is evaluated on the fact's value: a null read as zero, a «below» that is above, a number the fact does not carry are refused. A hypothesis rests on accepted observations, takes a cause from the caller's vocabulary and an ablation from its allowlist, and states what would falsify it.
- **No causality claimed, nothing run.** A statement worded as a proven cause («ha causato», «due to», «certainly») is refused. `suggestions_of` gives a kind, the hypothesis and its evidence refs: no period, no parameter, no queue. The application's broker maps the kind to a run outside its sealed period, or refuses.
- **Contradictions surface.** Facts of the same quantity from different sources that disagree are `analysis.conflicts`, and what rests on them is flagged `contradicted_evidence`; a cause other than the deterministic one is flagged `differs_from_deterministic_cause`.
- **Text is data**: notes go as JSON strings, and a sentence that reads as an instruction cannot be quoted.
- **Local first.** Any `ChatClient`, JSON mode, one repair; then `analyse_by_rules` (the application's own cause restated) or, with `fallback="none"`, `answered=False`.

The eval on 10 reviewed dossiers (`make eval-failure`, offline, $0) and its limits are in [docs/failure-eval.md](docs/failure-eval.md): no language model has been measured yet.

## Knowledge drafts

`limen_agents.knowledge` drafts text for a research book, such as a chapter, a page or a change proposal. It uses **only the published reports the application supplies**, for example Limen's `docs/misure` files with their provenance. The result is a `KnowledgeDraft` for a person to review. It never publishes, never writes to GitHub or to a file, never opens a URL, and never reads a holdout.

```python
from limen_agents.knowledge import (
    DraftScope,
    PublishedReport,
    draft_knowledge,
    render_markdown,
    review,
)

reports = [PublishedReport.from_archive(md, provenance, subject="#712", outcome="negative")]
scope = DraftScope(
    title="Frane: cosa sappiamo",
    question="...",
    as_of=today,
    subjects=("#712",),
    targets=frozenset({"docs/book/05-misurare.md"}),
    holdout=(sealed_start, sealed_end),
)
draft = await draft_knowledge(client, reports, scope)  # fallback="rules" by default
print(render_markdown(draft))  # an Italian draft, marked as one
draft = review(draft, reviewer="...", decision="approved", at=now)  # still not published
```

- **Four kinds of statement**: `measurement` (dated by its report, with the commit), `negative_result`, `implemented` and `hypothesis`. Each kind needs the right report behind it. A measurement cites a measurement or decision report, an implemented status cites a status report, and a negative result cites a report whose outcome is negative or inconclusive.
- **Every statement is checked**: its quotes must be verbatim in the report (`find_quote`), its numbers must be in its quotes (`unknown_numbers`), its references (URLs, DOIs, `#N`) must be in the cited reports, and its words must overlap the quotes (`lexical_support`). An application can add its own `semantic` check.
- **Sealed reports stay sealed**: a report whose period touches `scope.holdout`, or dated after `as_of`, is excluded before the call, and its text is never sent.
- **Stale and contradictory evidence is said, not smoothed**: an old report flags its statement `stale`. A superseded report cannot carry a finding on its own. When reports on a subject disagree, a finding must cite both sides, and the conflict is listed. A subject with no finding is listed as *not measured*.
- **Local first**: any `ChatClient` works, in JSON mode with one repair. `draft_by_rules` is the deterministic fallback, and it only quotes the reports.

The eval (`make eval-knowledge`, offline, $0) and its limits are in [docs/knowledge-eval.md](docs/knowledge-eval.md). No language model has been measured yet.

## Checks

`unknown_numbers(text, source)` gives the numbers of a text that are not in the message the model received. `evaluate_briefing` adds the rules of a public briefing: length, no lists, no alarm terms, no orders to the reader. These are pure functions, with no model.

## Live check of the agents (#24)

The four development suites (Ground Truth, reviewer, failure, knowledge) ship in the package as `limen_agents.evals`, so an application can measure a real model on them on a schedule. `run_live(client, capabilities=probe(...), is_paid=...)` runs every live arm next to its deterministic baseline and returns a `LiveReport` with the gates of #24, each `GO`, `NO-GO` or `inconclusive`:

- **G2**: the reviewer, failure and knowledge suites in one call against their rules. The tool loop is measured only on a client that can call tools; a JSON-only client leaves it not measured, and local tool calling stays off.
- **G3**: precision, recall and F1 of the extraction against the rules with the gazetteer.
- **G4**: the probe (JSON mode, tool calling) and any answer served by a paid model (cloud egress).

The criteria (`Thresholds`: answered share 80 %, non-inferiority margin 0.05 on the quality against the rules, at most 10 % of calls in error) are fixed in the release, before any run. A number not measured is `None`, never 0. An unreachable endpoint (the probe's JSON step not measured) runs no suite and leaves every gate `inconclusive`; so does a suite whose calls mostly raised: that measures the infrastructure, not the model. A `BudgetExceededError` stops the run and leaves every verdict `None` (not measured). `cases_per_suite=n` runs a pilot: n cases spread over each suite, the same for the model and its rules, so a weekly run on a paid model costs little. Without a probe and without `is_paid` (a run on a cloud model by choice) G4 is left out. The verdict enables nothing by itself.

```bash
make eval-live ARGS="--base-url http://127.0.0.1:8091 --model qwen3.5-9b --paid fast-cloud,quality-cloud"
```

## Agent eval

[`evals/`](evals/README.md) measures Claude answering through this server: 31 questions on the ISPRA data (an area's hazard and exposure, rankings, landslide counts, a point, monitoring, code meanings, three traps), each graded against a truth recomputed from the live IdroGEO API on every run, plus whether the answer cites ISPRA and whether the model checked its numbers. The eval builds its server with `create_server(extra_tools=...)`, adding the readings of `ispra_idrogeo.facts`; those tools are not in the package.

```bash
make eval-dry                    # offline: an oracle in place of Claude, no key, $0; CI runs it
ANTHROPIC_API_KEY=… make eval ARGS="--limit 5"   # live pilot, about $0.25 on claude-sonnet-5-5
```

The key is read only from `ANTHROPIC_API_KEY`. All 31 cases cost about $1.50 on `claude-sonnet-5-5` (the default) and twice that on `claude-opus-5-5` (`ARGS="--model claude-opus-5-5"`); the report gives the measured cost.

## Limits

- **Some sources need set-up.** Without a CLMS key `ground_motion` answers with an error that names the variables, without a filled GloFAS store `river_discharge` does the same, and without the tile's table on disk `ground_motion_before` answers with the `egms init` command that fetches it; in `evidence` those readings are left out. The first EGMS read of a point downloads its tile, about 60 MB.
- **The motion before a day is not calibrated.** The minimums of `ground_motion_before` (points, acquisitions, a year of history, two standard errors) are limen-core's conservative choices; nobody has yet measured that a change tells the cells with a landslide from the others. InSAR misses fast motion.
- **Flood activations are by country.** The Rapid Mapping list has no geometry: find the code with `flood_activations`, then read one activation with `flood_activation_summary` and `flood_water`. `flood_water` takes a circle around a point; a place with its own boundary (a municipality) is read in Python with `limen_core.evidence.flood_water_over_place`, or added by an application as its own tool.
- **No model is called by this package unless you configure one.** The default A2A answer is deterministic.
- **The faithfulness check finds invented numbers, not misplaced ones.** A true number said of the wrong thing passes it.
- **The servers have no authentication.** They listen on 127.0.0.1; see [SECURITY.md](SECURITY.md).
- **Not an alert service.** The official alert is the criticality bulletin of the Civil Protection Department and of the Region.

## Licence

Apache-2.0. The data read by the tools keep their own licences: DPC and IFFI CC BY-SA 4.0; INGV, EFFIS, NASA FIRMS, GloFAS, Copernicus EMS and EGMS as stated in each answer.
