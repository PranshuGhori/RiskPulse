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

.PHONY: models
models: ## Phase 4 run (policy v2, default dataset): zoo + TF models + ensemble (reports/phase4/simulator)
	uv run riskpulse train baselines data/features/default --policy 2 --deep --report-dir reports/phase4/simulator

.PHONY: baselines
baselines: ## Train, decide (ADR-0015), then evaluate the baseline zoo (writes reports/phase3/simulator)
	uv run riskpulse train baselines data/features/default --policy 2 --report-dir reports/phase3/simulator

.PHONY: external-ulb
external-ulb: ## Phase 2b: fetch ULB from OpenML (pinned hash) and run the protocol
	uv run riskpulse external fetch ulb
	uv run riskpulse external run ulb

.PHONY: bench-ml
bench-ml: ## Component benchmarks: feature engine and model inference
	uv run python benchmarks/bench_features.py --dataset data/sim/default --days 14
	uv run python benchmarks/bench_models.py --features data/features/default

# ---------------------------------------------------------------- phase 3: streaming
.PHONY: t2
t2: ## Run the T2 snapshot aggregator (ADR-0016); metrics on :9111
	RISKPULSE_OBSERVABILITY__METRICS_PORT=9111 uv run riskpulse stream t2

.PHONY: score
score: ## Run a scoring worker (ADR-0017); metrics on :9110 (one per process: SCORER_PORT=...)
	RISKPULSE_OBSERVABILITY__METRICS_PORT=$${SCORER_PORT:-9110} uv run riskpulse stream score

.PHONY: persist
persist: ## Run the Cassandra persistence writer; metrics on :9112 (needs the cassandra service)
	RISKPULSE_OBSERVABILITY__METRICS_PORT=9112 uv run riskpulse stream persist

.PHONY: bench-scoring
bench-scoring: ## Pipeline benchmark: in-process scoring incl. the Redis round trip (needs redis); ENGINE=auto|native|python
	uv run python benchmarks/bench_scoring.py --dataset data/sim/default --engine $(or $(ENGINE),auto)

.PHONY: bench-stream
bench-stream: ## End-to-end benchmark: simulator → Kafka → T2 + scorer → Kafka (needs make up)
	uv run python benchmarks/bench_stream.py --events 300000 --rate 5000

# ---------------------------------------------------------------- phase 5: native engine
CMAKE := uvx --from cmake cmake

.PHONY: native
native: ## Build and install the rp_native Python module (ADR-0019); needs a C++20 compiler
	uv sync --inexact --extra ml --extra native --reinstall-package riskpulse-native

.PHONY: native-tools
native-tools: ## Build the standalone C++ benchmark and tests (Release) into build/native-release
	$(CMAKE) -S native -B build/native-release -DRP_BUILD_PYTHON=OFF -DRP_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build build/native-release

SPARK_IMAGE ?= riskpulse-spark:dev
# The image holds the JRE and dependencies; the code is the working tree's (mounted).
SPARK_RUN = docker run --rm -m 3g --cpus 4 -e PYTHONPATH=/app/src -v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/src:/app/src:ro" $(SPARK_IMAGE)

.PHONY: spark-image
spark-image: ## Build the Spark batch image (JRE 17 + spark extra; ADR-0023)
	docker build -f Dockerfile.spark -t $(SPARK_IMAGE) .

.PHONY: backfill-spark
backfill-spark: ## Spark backfill, checked bit for bit: make backfill-spark DATASET=default
	$(SPARK_RUN) features backfill-spark data/sim/$(or $(DATASET),default) -o data/features/$(or $(DATASET),default)-spark --check-against data/features/$(or $(DATASET),default)

.PHONY: spark-test
spark-test: ## Spark backfill of the small dataset, checked bit for bit against the reference
	uv run riskpulse features backfill data/sim/small -o data/features/small-reference
	$(SPARK_RUN) features backfill-spark data/sim/small -o data/features/small-spark --master "local[4]" --check-against data/features/small-reference

.PHONY: alerts-test
alerts-test: ## Validate the Prometheus config and unit-test the alert rules (ADR-0021)
	docker run --rm --entrypoint promtool -v "$(CURDIR)/infra/prometheus:/etc/prometheus:ro" prom/prometheus:v3.5.0 check config /etc/prometheus/prometheus.yml
	docker run --rm --entrypoint promtool -v "$(CURDIR)/infra/prometheus:/etc/prometheus:ro" -w /etc/prometheus/tests prom/prometheus:v3.5.0 test rules drift_test.yml

.PHONY: drift-report
drift-report: ## Offline drift report: make drift-report FEATURES=... DAYS=a:b REFERENCE=c:d [BY=7]
	uv run riskpulse monitor drift $(FEATURES) --days $(DAYS) --reference $(REFERENCE) --by $(or $(BY),1) --out reports/drift/$(notdir $(FEATURES))-$(subst :,-,$(DAYS)).json

.PHONY: native-test
native-test: ## C++ tests (incl. 20k fuzzed blobs) under AddressSanitizer + UBSan
	$(CMAKE) -S native -B build/native-asan -DRP_BUILD_PYTHON=OFF -DRP_BUILD_TOOLS=ON -DRP_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug
	$(CMAKE) --build build/native-asan
	build/native-asan/rp_engine_tests

.PHONY: parity
parity: ## Native vs Python on every validation row of BUNDLE (reports/phase5/parity)
	uv run riskpulse models parity $(BUNDLE) data/features/default -o reports/phase5/parity/$(BUNDLE).json

.PHONY: bench-inference
bench-inference: native-tools ## Component benchmark: Python vs native vs standalone C++ (ADR-0019 §6)
	uv run python benchmarks/bench_inference.py --features data/features/default

# ---------------------------------------------------------------- demo
.PHONY: demo
demo: ## Everything, one command: demo models, image, stack, live scoring, summary (needs Docker + uv)
	scripts/demo.sh

.PHONY: demo-status
demo-status: ## Summary of the running demo (scored, decisions, engine, latency) from Prometheus
	scripts/demo.sh status

.PHONY: demo-down
demo-down: ## Remove the demo's containers and volumes (project riskpulse-demo; dev stack untouched)
	scripts/demo.sh down

# ---------------------------------------------------------------- image
.PHONY: image
image: ## Build the service image
	docker build -t ghcr.io/riskpulse/riskpulse:local .
