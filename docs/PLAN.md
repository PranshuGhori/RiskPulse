# RiskPulse — Phased Implementation Plan

The design behind this plan is in [ARCHITECTURE.md](ARCHITECTURE.md). Each phase ends in a
working, tested state with explicit exit criteria. The order is chosen to **reduce the
biggest risks first**:

1. **ML signal before infrastructure.** If the simulator and features don't produce a
   learnable but non-trivial problem, no amount of Kafka plumbing helps. Phases 1–2 settle
   that offline, cheaply.
2. **Training/serving consistency before scale.** The feature spec and the parity tests come
   before the streaming path, not after it.
3. **Measure before optimizing.** The C++ work (Phase 5) starts only once a Python baseline
   latency exists to beat.

## Status

| Phase | Status |
|---|---|
| 0 Foundations | ✅ Done (2026-12-10) |
| 1 Simulator and event contracts | ✅ Done (2026-12-10) |
| 2 Features, offline pipeline, baselines | Next |
| 2b Independent dataset validation | Planned |
| 3–8 | Planned |

## Cross-cutting tracks (every phase contributes)

| Track | Rule | Reference |
|---|---|---|
| **Replay safety** | Every new state mutation ships with a duplicate-delivery test | [ADR-0006](adr/0006-replay-safety.md) |
| **Observability** | Every new component exports RED metrics and `build_info`, and appears on a provisioned dashboard before it counts as done | [ADR-0008](adr/0008-observability.md) |
| **Model versioning and rollback** | From Phase 2 on, every trained model is an immutable bundle with a model card, including baselines. Registry and rollback land in Phase 5; automatic rollback in Phase 6 | [ADR-0007](adr/0007-model-versioning-and-rollback.md) |
| **Measured claims** | Every performance number links to a JSON result in `benchmarks/results/` | [BENCHMARKS.md](BENCHMARKS.md) |
| **CI/CD** | Lint, strict types, unit tests (coverage ≥ 85%), integration tests against live services, image build, CodeQL. Images go to GHCR from `main` and from tags | `.github/workflows/` |

---

## Phase 0 — Foundations ✅

Delivered: a `uv` project pinned to Python 3.12 with a lockfile; typed settings; structured
logging; Prometheus conventions; a Docker Compose stack with profiles and **measured** memory
limits; idempotent topic provisioning and checksummed CQL migrations; a Makefile; and
pre-commit hooks. CI/CD: lint, strict mypy, unit tests with an 85% coverage gate, integration
tests against live Kafka, Redis and Cassandra, an image build and smoke test, CodeQL,
Dependabot, a weekly full-stack dependency smoke test, and release to GHCR (multi-arch,
SBOM, provenance attestation). Repository standards: LICENSE, CONTRIBUTING, SECURITY,
CHANGELOG, PR and issue templates, ADRs.

| Exit criterion | Result |
|---|---|
| The full stack imports on the pinned Python | ✅ TF 2.22, PySpark 4.3, sklearn 1.10, cassandra-driver 3.30, confluent-kafka 2.16 on 3.12 ([ADR-0002](adr/0002-python-version-and-dependencies.md)) |
| The `core` stack is healthy within the memory budget | ✅ about 1.45 GB idle, all health checks green ([ADR-0003](adr/0003-local-infrastructure.md)) |
| CI passes | ✅ Locally: ruff, mypy `--strict` (28 files), 83 tests at 91% coverage; actionlint is clean. The first GitHub run happens on the first push |

## Phase 1 — Transaction simulator and event contracts ✅

Delivered: versioned contracts (`TransactionEvent`, `LabelEvent`, `ScoredTransaction`); an
agent-based simulator with five fraud scenarios, friendly-fraud label noise, merchant
breaches feeding a stolen-card pool, delayed labels and drift phases; a Parquet sink with a
content-hash manifest; and a Kafka sink with event-time ordering, an idempotent producer,
pacing, resume, and background prefetch. See [SIMULATOR.md](SIMULATOR.md).

| Exit criterion | Target | Result |
|---|---|---|
| Generate 8 weeks to Parquet | a few minutes | ✅ **4.47M transactions in 21 s** (224 MB peak memory) |
| Stream to Kafka | ≥ 5,000 events/s | ✅ **59k events/s** maximum and a sustained 9.5k events/s paced, with ack p99 39 ms ([BENCHMARKS.md](BENCHMARKS.md)) |
| Determinism | same seed gives identical output | ✅ byte-identical Parquet (tested), and legitimate traffic is independent of the fraud config (tested) |
| Scenario signatures | each scenario detectable by its intended feature tier | ✅ one test per signature |

## Phase 2 — Feature spec, offline features, baseline models

- `features/spec.py`: the single source of truth for every T0–T3 feature.
- Python reference implementation of the T1 semantics (bucketed windows, Welford, haversine,
  device novelty).
- Spark batch backfill: point-in-time-correct T1 replay, T2 as-of join with simulated
  staleness, T3 profiles. Spark SQL is used for the aggregate definitions.
- Evaluation harness: out-of-time split, PR-AUC, recall at FPR, FPR at threshold,
  precision at k, calibration, dollar-weighted recall, bootstrap confidence intervals, and an
  HTML/Markdown report.
- Baselines: logistic regression, HistGradientBoosting, Isolation Forest.
- **Simulator calibration loop:** if the baselines score near 1.0, the problem is too easy.
  Tune the overlap and label noise until the logistic regression is clearly beaten by the
  GBM and neither is perfect.

**Exit criteria:** a reproducible `make train-baseline` produces an evaluation report, the
GBM meets the PR-AUC target or the gap is understood, and the Python reference matches the
Spark backfill on a fixed sample.

## Phase 2b — Independent dataset validation

See [ADR-0005](adr/0005-simulator-and-external-validation.md) §4.

- Download scripts that use the user's own credentials. Each dataset's license and terms are
  recorded and checked before use. Data is never committed, and checksums go into a
  manifest.
- Adapters: **IBM TabFormer** maps to `TransactionEvent`, so the full feature pipeline runs on
  data from an independent generator. **IEEE-CIS** (real e-commerce) and **ULB** (real
  card transactions, PCA-anonymised) run through the same training and evaluation harness
  on their native features.
- A report compares the model ranking, PR-AUC and recall at fixed FPR, and calibration across
  the simulator and each external dataset. Large disagreements are investigated, never
  tuned away.

**Exit criteria:** `make validate-external` reproduces the comparison report for each
dataset the user has downloaded, and the report states clearly which conclusions hold
beyond the simulator.

## Phase 3 — Streaming path, end to end

- Redis Lua script for T1: de-duplication, read and update, and return in one round trip.
  Hash-tagged keys.
- Spark Structured Streaming job: T2 windowed aggregates from `txn.raw` and `txn.labels` to
  Redis through `foreachBatch` (idempotent by `batch_id`), with checkpointing.
- Scoring worker: consume, validate, fetch features, score (Python model for now), decide,
  produce to `txn.scored`, then commit. DLQ handling. Graceful shutdown and rebalance
  handling.
- Persistence writer: Kafka to Cassandra, async with prepared statements and backpressure.
- **Online/offline parity test:** replay a fixed sequence through Redis plus the scorer, and
  through the Spark backfill; every feature must match.
- **Replay-safety tests** (ADR-0006): a property test with arbitrary duplicate deliveries
  must produce the same state and the same per-event features. A scorer killed mid-batch
  must not double-count any counter.
- Observability: scorer RED metrics, consumer lag, feature staleness, and a dashboard.
- Integration tests with Testcontainers.

**Exit criteria:** `make demo` runs simulator → Kafka → scoring → Cassandra end to end, the
parity test passes in CI, and the first latency and throughput numbers are recorded as the
**Python baseline**.

## Phase 4 — TensorFlow models and ensemble

- Deep tabular classifier (embeddings plus MLP, weighted loss or focal loss) and an
  autoencoder trained on legitimate traffic only.
- Stacker fitted on the validation fold, calibration, and two-threshold decision policy
  chosen against FPR budgets. Rules layer.
- Degraded-mode model (T0 features only) for when Redis is down.
- Ablation report: each model alone against the ensemble, and the autoencoder's
  contribution on scenarios *held out of training* (novelty detection).

**Exit criteria:** the ensemble beats the best single model on PR-AUC (or the report shows
why not), and all metric targets are met or explained.

## Phase 5 — Serving: FastAPI, registry, C++ native core

- Model registry (ADR-0007): immutable, content-hashed bundles with model cards (dataset
  fingerprint, feature-spec version, git SHA, metrics). An atomic `model:champion` pointer,
  hot reload, an audit log, and `riskpulse models promote|rollback`. A CI test promotes a
  model, rolls it back, and asserts the previous version is serving.
- OpenTelemetry tracing with the trace context carried in Kafka headers.
- FastAPI: `POST /v1/score`, `GET /v1/cards/{id}/transactions`, `GET /v1/models/current`,
  `/healthz`, `/readyz`, `/metrics`.
- `rp_native`: feature assembler (vector layout from a header generated from the spec), tree
  ensemble engine, and dense forward pass. pybind11, with the GIL released for batch calls.
- Exporters: HistGB to flat node tables, and Keras to a weight blob. Parity tests (Hypothesis)
  check native against Python against TF.
- Benchmarks: Python reference against native against ONNX Runtime or Treelite as a
  reference point; single-row p50/p99 and batch throughput.

**Exit criteria:** native outputs match the reference within 1e-5, and native latency meets
its target with a measured speed-up over the Phase 3 baseline.

## Phase 6 — Monitoring, drift, automated retraining

- Monitor service: PSI and KS against frozen reference bins, score drift, label-matured
  PR-AUC and recall. Prometheus exporters and Grafana dashboards (operations, model quality,
  drift).
- Retraining controller: trigger policy with cooldown → Spark extract → train → gates →
  register → shadow → promote. **Automatic rollback** when post-promotion guardrails are
  breached (error rate, p99 latency, decline rate, score PSI against the shadow baseline).
- **Drift experiment:** run the simulator with a drift schedule (benign seasonal shift, then
  a new attack type), and show the monitor raising the right alarms, retraining, and recall
  recovering.

**Exit criteria:** the drift experiment is reproducible from one command and documented with
charts.

## Phase 7 — AWS SageMaker

- BYOC image with `serve` and `train` entry points. The local contract test (`/ping` and
  `/invocations`) runs in CI.
- Terraform for S3, ECR and the IAM execution role. SageMaker SDK scripts for the training
  job, the Model Package Group, and an endpoint with production variants.
- `SageMakerBackend` for the scorer, and a latency comparison against in-process scoring.
- Optional: a SageMaker Pipelines definition that mirrors the local retraining controller.

**Exit criteria:** the container passes the local contract tests. With AWS credentials and
explicit approval, one training job and one endpoint run, are benchmarked, and are torn down.

## Phase 8 — Hardening, benchmarking, documentation

- Chaos tests: kill the scorer, Redis, Spark, Cassandra or the broker during a run, and
  assert that no transaction is lost and no state is double-counted (§10 invariants).
- Load and soak tests: sustained throughput, consumer-lag behaviour, and a memory-leak check
  over a 1-hour soak.
- `docs/BENCHMARKS.md` with the hardware and commit, then the runbook, ADRs, and a README
  quick start.

**Exit criteria:** every engineering target in §11 has a measured value, a method, and a
link to raw results.

---

## Key risks

| Risk | Mitigation |
|---|---|
| 8 GB of RAM can't run everything at once (measured: about 6 GB swap in use before anything started) | Compose profiles with measured limits, Spark started on demand, the full integration suite on 16 GB CI runners, and swapping noted on every benchmark |
| The synthetic data is too easy, so the metrics mean little | Calibration loop in Phase 2, label noise, mimicry, and baselines always reported |
| Online and offline features diverge | Single spec, generated layouts, parity tests as a CI gate |
| Dependency drift breaks the full stack | Resolved: smoke test passed in Phase 0 and is re-run weekly in CI |
| AWS cost or access | Everything verifiable locally, and AWS steps run only when explicitly requested |

## Decisions from the project owner (2026-12-10)

1. **AWS stays optional, with no paid infrastructure for now.** Phase 7 delivers a locally
   verified SageMaker container and the deployment scripts. Nothing is deployed to AWS
   without an explicit request.
2. **The project will be public on GitHub.** CI/CD, repository standards, and GHCR image
   publishing (free for public repositories) are set up from Phase 0.
