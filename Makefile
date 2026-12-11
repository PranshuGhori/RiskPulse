# RiskPulse developer entry points. Run `make help` for the list.
SHELL := /bin/bash
.DEFAULT_GOAL := help

COMPOSE    := docker compose -f infra/docker-compose.yml
PROFILE    ?= core
SIM_CONFIG ?= configs/simulator/default.yaml
SIM_NAME   := $(basename $(notdir $(SIM_CONFIG)))

.PHONY: help
help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n",$$1,$$2}'

# ---------------------------------------------------------------- setup
.PHONY: install
install: ## Install dev environment (core deps + dev tools) and git hooks
	uv sync --extra ml
	uv run pre-commit install

.PHONY: install-all
install-all: ## Install including the heavy ml (TensorFlow, sklearn) and spark extras
	uv sync --all-extras

# ---------------------------------------------------------------- quality
.PHONY: fmt
fmt: ## Format and autofix
	uv run ruff format .
	uv run ruff check --fix .

.PHONY: lint
lint: ## Format check, lint, strict type check
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy

.PHONY: test
test: ## Unit tests with coverage gate
	uv run pytest tests/unit --cov --cov-report=term --cov-fail-under=85

.PHONY: test-integration
test-integration: ## Integration tests against the running stack (make up first)
	RISKPULSE_INTEGRATION=1 uv run pytest tests/integration

.PHONY: check
check: lint test ## Everything CI runs without containers

# ---------------------------------------------------------------- local stack
.PHONY: up
up: ## Start the stack; PROFILE=core (default), or e.g. PROFILE="core observability"
	$(COMPOSE) $(foreach p,$(PROFILE),--profile $(p)) up -d --wait

.PHONY: down
down: ## Stop the stack (data volumes are kept)
	$(COMPOSE) --profile core --profile observability --profile app down

.PHONY: reset
reset: ## Stop the stack and DELETE its data volumes (Kafka, Redis, Cassandra, Prometheus)
	$(COMPOSE) --profile core --profile observability --profile app down --volumes

.PHONY: bootstrap
bootstrap: ## Create Kafka topics and apply Cassandra migrations (idempotent)
	uv run riskpulse infra bootstrap

.PHONY: health
health: ## Check Kafka, Redis and Cassandra connectivity
	uv run riskpulse infra health

.PHONY: stats
stats: ## Container memory and CPU usage
	docker stats --no-stream --format 'table {{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}' | grep -E 'NAME|riskpulse'

# ---------------------------------------------------------------- simulator
.PHONY: sim-data
sim-data: ## Generate a reproducible Parquet dataset into data/sim/<name> (SIM_CONFIG=...)
	uv run riskpulse sim generate -c $(SIM_CONFIG) -o data/sim/$(SIM_NAME) --overwrite

.PHONY: sim-stream
sim-stream: ## Stream the simulation into Kafka at one simulated hour per second
	uv run riskpulse sim stream -c $(SIM_CONFIG) --speedup 3600

# ---------------------------------------------------------------- benchmarks
.PHONY: bench
bench: ## Phase 1 benchmarks (needs make up); JSON results go to benchmarks/results/
	uv run python benchmarks/bench_simulator.py --kafka localhost:9092

.PHONY: features
features: ## Backfill point-in-time features for the default dataset
	uv run riskpulse features backfill data/sim/default -o data/features/default

.PHONY: baselines
baselines: ## Train/evaluate the Phase 2 baseline zoo (writes reports/phase2/simulator)
	uv run riskpulse train baselines data/features/default --report-dir reports/phase2/simulator

.PHONY: external-ulb
external-ulb: ## Phase 2b: fetch ULB from OpenML (pinned hash) and run the protocol
	uv run riskpulse external fetch ulb
	uv run riskpulse external run ulb

.PHONY: bench-ml
bench-ml: ## Component benchmarks: feature engine and model inference
	uv run python benchmarks/bench_features.py --dataset data/sim/default --days 14
	uv run python benchmarks/bench_models.py --features data/features/default

# ---------------------------------------------------------------- image
.PHONY: image
image: ## Build the service image
	docker build -t ghcr.io/riskpulse/riskpulse:local .
