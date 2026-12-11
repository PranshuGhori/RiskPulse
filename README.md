# RiskPulse

**A real-time fraud detection platform for payment-card transactions**, built the way a
production system would be: streaming ingestion, online feature computation, supervised and
anomaly models, low-latency scoring, historical storage, drift monitoring, and automated
retraining with rollback.

> **Status:** Phase 0 (foundations) and Phase 1 (transaction simulator) are complete. See the
> [plan](docs/PLAN.md) for what comes next.

| | |
|---|---|
| Stack | Python 3.12 · C++20 · SQL/CQL · Kafka 4.4 (KRaft) · Spark 4.3 · scikit-learn · TensorFlow · Redis 8 · Cassandra 5 · FastAPI · AWS SageMaker (optional) · Docker |
| Quality gates | ruff · mypy `--strict` · pytest (unit tests with an 85% coverage gate, plus integration tests against live Kafka, Redis and Cassandra) · CodeQL · Dependabot |
| Delivery | Multi-arch image to GHCR, with SBOM and provenance attestation |

## Architecture at a glance

```mermaid
flowchart LR
    SIM[Simulator] -->|txn.raw / txn.labels| K[(Kafka)]
    K --> SC[Scoring workers<br/>Python + C++]
    SC <--> R[(Redis<br/>online features)]
    K --> SP[Spark Structured Streaming] --> R
    SC -->|txn.scored| K
    K --> PW[Persistence] --> C[(Cassandra)]
    K --> MON[Drift monitor] --> RT[Retraining] --> REG[(Model registry)] --> SC
    API[FastAPI] --> SC
```

The full design, with trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The decision
records: [docs/adr/](docs/adr/README.md).

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) and Docker with Compose v2.

```bash
make install                       # Python 3.12 env, dev tools, git hooks
make check                         # lint + strict types + unit tests

make sim-data SIM_CONFIG=configs/simulator/small.yaml   # dataset in about 1 s
uv run riskpulse sim summary data/sim/small

make up                            # Kafka + Redis + Cassandra (~1.5 GB of RAM)
make bootstrap                     # topics + Cassandra migrations (idempotent)
make health
uv run riskpulse sim stream -c configs/simulator/small.yaml --speedup 3600
make test-integration

make up PROFILE="core observability"   # + Prometheus :9090, Grafana :3000
```

If a port clashes with another local service, see [CONTRIBUTING.md](CONTRIBUTING.md#development-setup).

## Measured so far

From [docs/BENCHMARKS.md](docs/BENCHMARKS.md), measured on an 8 GB M3 under memory pressure:

| | |
|---|---|
| Dataset generation | 4.47M transactions (8 weeks, 50k customers) in **21 s**, 224 MB peak RSS, reproducible down to the byte |
| Kafka production (`acks=all`, idempotent) | **59k events/s** maximum. At a sustained 10k/s: ack p50 6.4 ms, p99 39 ms |

Fraud-detection metrics (PR-AUC, recall at fixed FPR, false-positive rate), scoring latency
and pipeline throughput are reported from Phase 2 onwards, against the targets in
[ARCHITECTURE §11](docs/ARCHITECTURE.md#11-engineering-targets).

## Documentation

- [Architecture](docs/ARCHITECTURE.md) · [Plan](docs/PLAN.md) · [ADRs](docs/adr/README.md)
- [Simulator](docs/SIMULATOR.md) · [Benchmarks](docs/BENCHMARKS.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## Data notice

All data is synthetic. No real cardholder data is used or needed. Public datasets used for
independent validation (Phase 2b) are downloaded by each user under the dataset's own terms
and are never redistributed by this repository.

## License

[MIT](LICENSE)
