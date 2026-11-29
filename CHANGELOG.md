# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
