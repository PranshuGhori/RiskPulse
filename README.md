# RiskPulse

**A real-time fraud detection platform for payment-card transactions**, built the way a
production system would be: streaming ingestion, online feature computation, supervised and
anomaly models, low-latency scoring, historical storage, drift monitoring, and automated
retraining with rollback.

> **Status:** Phases 0–3 are complete: foundations, transaction simulator, point-in-time
> features, calibrated baselines under a pre-registered promotion policy, and the streaming
> path (Kafka → Redis online features → scoring → Kafka → Cassandra) with bit-exact
> online/offline parity. Phase 2b is done for ULB; adapters for TabFormer and IEEE-CIS are
> ready, and their runs are the
> [verification still pending](docs/PLAN.md#pending-verification-carried-forward-not-yet-run).
> Spark Structured Streaming was deferred in favour of an exact snapshot aggregator
> ([ADR-0016](docs/adr/0016-online-feature-path.md)).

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
    K --> SP[T2 snapshot aggregator] --> R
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

make sim-data                      # default 8-week dataset (4.47M transactions, ~20 s)
make features                      # point-in-time feature backfill (~4 min)
make baselines                     # train/calibrate/evaluate the baseline zoo (~3 min)
make external-ulb                  # public ULB data from OpenML, pinned SHA-256

make up                            # Kafka + Redis + Cassandra (~1.5 GB of RAM)
make bootstrap                     # topics + Cassandra migrations (idempotent)
make health
uv run riskpulse sim stream -c configs/simulator/small.yaml --speedup 3600
make test-integration

make up PROFILE="core observability"   # + Prometheus :9090, Grafana :3000

# streaming path (Phase 3), each in its own terminal, after make up / bootstrap / baselines
make t2                            # T2 snapshot aggregator (metrics :9111)
make score                         # scoring worker (metrics :9110)
make persist                       # Kafka → Cassandra writer (metrics :9112)
make sim-stream                    # feed it
make bench-stream                  # or: the measured end-to-end benchmark
```

If a port clashes with another local service, see [CONTRIBUTING.md](CONTRIBUTING.md#development-setup).

## Measured so far

From [docs/BENCHMARKS.md](docs/BENCHMARKS.md), measured on an 8 GB M3 under memory pressure:

| | |
|---|---|
| Dataset generation | 4.47M transactions (8 weeks, 50k customers) in **21 s**, 224 MB peak RSS, reproducible down to the byte |
| Kafka production (`acks=all`, idempotent) | **59k events/s** maximum. At a sustained 10k/s: ack p50 6.4 ms, p99 39 ms |
| Online/offline feature parity | All 34 features **bit for bit** equal between the Redis online path and the offline reference (about 19.5k transactions; duplicate-delivery property and crash-before-commit tests included) |
| Scoring, one transaction, in process incl. Redis | p50 **0.95 ms**, p99 **3.47 ms** (target 1 ms / 5 ms) |
| End to end (producer → Kafka → T2 + scorer → Kafka → consumer) | **5,029 transactions/s** with 2 scorers, 0 lost; p50 35 ms. At 2,000/s: p50 19 ms, p99 63 ms. Tails at 5k/s are queueing on a contended laptop ([details](docs/BENCHMARKS.md#phase-3-streaming-path)) |

Detection quality, with a temporal split and label cutoff, thresholds fixed on validation,
and 95 % card-level bootstrap CIs
([full report](reports/phase2/simulator/REPORT.md)):

| Model (simulator test weeks) | PR-AUC | Recall @ FPR 0.1 % | Realised FPR / recall at the 1 % threshold |
|---|---|---|---|
| HistGradientBoosting | 0.648 [0.597, 0.694] | 0.838 [0.809, 0.858] | 0.97 % / 0.913 |
| Random forest | 0.629 [0.567, 0.680] | 0.822 [0.791, 0.847] | 0.88 % / 0.891 |
| Logistic regression | 0.615 [0.553, 0.662] | 0.778 [0.743, 0.809] | 0.52 % / 0.862 |
| Expert rules | 0.292 [0.244, 0.335] | 0.377 [0.341, 0.410] | 0.75 % / 0.497 |
| Same HGB, naive random split (leaky) | 0.760 | n/a | n/a |
| HGB on real ULB card data ([report](reports/phase2b/ulb/REPORT.md)) | 0.818 [0.733, 0.904] | 0.840 [0.758, 0.914] | 0.095 % / 0.840 (at the 0.1 % threshold) |

PR-AUC is measured against labels as an operator sees them (delayed chargebacks, including
friendly fraud). Against simulator ground truth, HGB reaches 0.905. Scoring latency is
measured end to end in Phase 3 (table above). Component numbers (feature engine, model
inference) are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and are labelled as such
([ADR-0014](docs/adr/0014-benchmark-taxonomy.md)).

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
