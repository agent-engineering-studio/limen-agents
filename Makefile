.PHONY: help check lint format typecheck test build docs eval eval-dry eval-ground-truth eval-reviewer eval-failure eval-knowledge eval-live

help:
	@echo "make check      lint, types and tests: the gate CI runs"
	@echo "make lint       ruff check and format check"
	@echo "make format     format and fix what ruff can fix"
	@echo "make typecheck  mypy --strict"
	@echo "make test       pytest with coverage"
	@echo "make build      the wheel and the sdist"
	@echo "make docs       the documentation site"
	@echo "make eval-dry   the agent eval offline: an oracle, no key, no cost"
	@echo "make eval       the agent eval of Claude (paid API calls, ANTHROPIC_API_KEY)"
	@echo "make eval-ground-truth  the event-extraction eval offline: rules and fakes, \$$0"
	@echo "make eval-reviewer      the scientific-reviewer eval offline: rules and fakes, \$$0"
	@echo "make eval-failure  the failure-intelligence eval offline: rules and fakes, \$$0"
	@echo "make eval-knowledge     the knowledge-draft eval offline: rules and fakes, \$$0"
	@echo "make eval-live          the live check of #24 on a gateway model: gates G2/G3/G4"

check: lint typecheck test

lint:
	uv run ruff check
	uv run ruff format --check

format:
	uv run ruff format
	uv run ruff check --fix

typecheck:
	uv run mypy

test:
	uv run pytest --cov --cov-report=term-missing

build:
	uv build

docs:
	uv run --group docs zensical build --clean --strict

# The agent eval (evals/): Claude on the MCP server. Not shipped in the package.
eval-dry:
	uv run python -m evals.run --dry $(ARGS)

# Paid API calls (about $0.05 a case on claude-sonnet-5-5): ARGS="--limit 5" for a pilot.
eval:
	uv run python -m evals.run $(ARGS)

# The event-extraction eval (#16), offline: rules, fake clients, no key, no cost.
# ARGS="--base-url http://127.0.0.1:8091 --model <local model>" adds a live arm.
eval-ground-truth:
	uv run python -m limen_agents.evals.ground_truth.run $(ARGS)

# The scientific-reviewer eval (#18), offline: rules, fake clients, no key, no cost.
# ARGS="--base-url http://127.0.0.1:8091 --model <local model>" adds a live arm.
eval-reviewer:
	uv run python -m limen_agents.evals.reviewer.run $(ARGS)
# The failure-intelligence eval (#17), offline: rules, fake clients, no key, no cost.
# ARGS="--base-url http://127.0.0.1:8091 --model <local model>" adds a live arm.
eval-failure:
	uv run python -m limen_agents.evals.failure.run $(ARGS)

# The knowledge-draft eval (#19), offline: rules, fake clients, no key, no cost.
# ARGS="--base-url http://127.0.0.1:8091 --model <local model>" adds a live arm.
eval-knowledge:
	uv run python -m limen_agents.evals.knowledge.run $(ARGS)

# The live check of #24: the probe, then the four live arms, as the gates G2, G3
# and G4 with a verdict (JSON). Needs a reachable gateway; a local model costs $0.
# ARGS="--base-url http://127.0.0.1:8091 --model <local model> --paid fast-cloud,quality-cloud"
eval-live:
	uv run python -m limen_agents.evals.live $(ARGS)
