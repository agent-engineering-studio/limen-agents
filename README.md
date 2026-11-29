# limen-agents

The AI module of [Limen](https://github.com/agent-engineering-studio/limen), an open early-warning system for landslides, floods and wildfires in Italy. It contains:
- the language model providers behind one interface, with a spending cap;
- the checks that keep a model's numbers honest;
- **the one MCP server of the project**;
- Limen as an **A2A agent**.

```bash
pip install "limen-agents[mcp]"        # the MCP server over the open-data libraries
pip install "limen-agents[a2a]"        # the A2A agent
pip install "limen-agents[providers]"  # the Anthropic and OpenAI SDKs
```

Python 3.12+. Apache-2.0.

## Where it sits

The project is split by job:

- **The open-data libraries** handle data and nothing else, and none of them has a server of its own. They are dpc-radar, rainfall-thresholds, ispra-idrogeo, ingv-shakemap, glofas-ewds, fwi-chain, effis-client, firms-client, copernicus-ems, egms-client and imageserver-export.
- **[limen-core](https://github.com/agent-engineering-studio/limen-core)** joins the libraries: scoring, verification, the evidence of a cell. It is the only package that reaches them.
- **[limen-ml](https://github.com/agent-engineering-studio/limen-ml)** trains and serves the models.
- **limen-agents** (this package) is where a language model enters: providers, budget, checks, and the servers for assistants and agents.
- **Limen** is the application: the database, the scheduler, the API, the alerts and the page. It uses limen-core and limen-agents.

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
- `flood_activations`: the Copernicus EMS Rapid Mapping activations of a country over the last days (copernicus-ems; public, no key);
- `ground_motion`: the EGMS ground velocity at a point (egms-client; needs a CLMS service key in `EGMS_SERVICE_KEY` or `EGMS_SERVICE_KEY_FILE`, read from the environment only);
- `evidence`: every reading a Limen analyst gets for a hazard on some places;
- `check_numbers`: the numbers of a text that are not in the results.

The instructions the model receives are the `ANSWER_RULES` of each library, joined. Every number must come from a result; `null` means not measured, never zero; nothing here is an alert.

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

## Checks

`unknown_numbers(text, source)` gives the numbers of a text that are not in the message the model received. `evaluate_briefing` adds the rules of a public briefing: length, no lists, no alarm terms, no orders to the reader. These are pure functions, with no model.

## Agent eval

[`evals/`](evals/README.md) measures Claude answering through this server: 31 questions on the ISPRA data (an area's hazard and exposure, rankings, landslide counts, a point, monitoring, code meanings, three traps), each graded against a truth recomputed from the live IdroGEO API on every run, plus whether the answer cites ISPRA and whether the model checked its numbers. The eval builds its server with `create_server(extra_tools=...)`, adding the readings of `ispra_idrogeo.facts`; those tools are not in the package.

```bash
make eval-dry                    # offline: an oracle in place of Claude, no key, $0; CI runs it
ANTHROPIC_API_KEY=… make eval ARGS="--limit 5"   # live pilot, about $0.25 on claude-sonnet-5-5
```

The key is read only from `ANTHROPIC_API_KEY`. All 31 cases cost about $1.50 on `claude-sonnet-5-5` (the default) and twice that on `claude-opus-5-5` (`ARGS="--model claude-opus-5-5"`); the report gives the measured cost.

## Limits

- **Some sources need set-up.** Without a CLMS key `ground_motion` answers with an error that names the variables, and without a filled GloFAS store `river_discharge` does the same; in `evidence` those readings are left out. The first EGMS read of a point downloads its tile, about 60 MB.
- **Flood activations are by country.** The Rapid Mapping list has no geometry; the observed water of one activation is in copernicus-ems (`water_over_a_place`, `activation_summary`), not a tool here yet.
- **No model is called by this package unless you configure one.** The default A2A answer is deterministic.
- **The faithfulness check finds invented numbers, not misplaced ones.** A true number said of the wrong thing passes it.
- **The servers have no authentication.** They listen on 127.0.0.1; see [SECURITY.md](SECURITY.md).
- **Not an alert service.** The official alert is the criticality bulletin of the Civil Protection Department and of the Region.

## Licence

Apache-2.0. The data read by the tools keep their own licences: DPC and IFFI CC BY-SA 4.0; INGV, EFFIS, NASA FIRMS, GloFAS, Copernicus EMS and EGMS as stated in each answer.
