PROVIDER := $(shell sed -n 's/^LLM_PROVIDER=//p' .env 2>/dev/null)
DOMAIN := $(shell sed -n 's/^DEMO_DOMAIN=//p' .env 2>/dev/null)
PUBLIC := $(if $(DOMAIN),-f deploy/docker-compose.public.yml)
PROFILE := $(if $(filter ollama,$(PROVIDER)),--profile ollama)
COMPOSE := docker compose --env-file .env $(PROFILE) -f deploy/docker-compose.yml $(PUBLIC)
LIVE := $(COMPOSE) -f deploy/docker-compose.live.yml

.PHONY: help install up up-live model down logs seed user doctor doctor-live scenarios test \
	test-integration test-live lint check eval eval-rules

help: ## show this list
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*##/ -/'

install: ## install Python and all packages
	uv sync

.env:
	@echo "Copy .env.example to .env and fill it in first." && exit 1

up: .env ## start services, on the internet too if .env has DEMO_DOMAIN
	mkdir -p evals/results && chmod a+rwx evals/results
	$(COMPOSE) up --build --detach --wait --remove-orphans
	$(COMPOSE) exec api python -m copilot.cli pull-model

up-live: .env ## start services connected to a running OpenTelemetry Demo
	mkdir -p evals/results && chmod a+rwx evals/results
	$(LIVE) up --build --detach --wait --remove-orphans
	$(LIVE) exec api python -m copilot.cli pull-model

model: ## download the Ollama model from .env
	$(COMPOSE) exec api python -m copilot.cli pull-model

down: ## stop services and keep the data
	$(COMPOSE) --profile ollama down

logs: ## follow the API log
	$(COMPOSE) logs --follow api

seed: ## load graph and vector data
	$(COMPOSE) exec api python -m copilot.cli seed

user: ## add an account or change its password. Example: make user NAME=asha
	$(COMPOSE) exec api python -m copilot.cli user $(NAME)

doctor: ## check databases, embeddings and LLM settings
	$(COMPOSE) exec api python -m copilot.doctor

doctor-live: ## also check the demo's metrics, traces and logs
	$(COMPOSE) exec api python -m copilot.doctor --live

scenarios: ## regenerate the synthetic scenarios
	uv run python -m evals.synthetic

test: ## run unit tests
	uv run pytest -m "not integration and not live"

test-integration: ## run integration tests, see CLAUDE.md for its variables
	uv run pytest -m integration

test-live: ## run tests that call the real LLM, costs money
	uv run pytest -m live

lint: ## fix formatting
	uv run ruff check --fix . && uv run ruff format .

check: ## run ruff and mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

eval: ## run the benchmark, costs money and asks first. Example: make eval ARGS="--setup multi"
	$(COMPOSE) exec api python -m evals.run $(ARGS)

eval-rules: ## score the two simple rules, free
	uv run python -m evals.run --rules-only --split all
