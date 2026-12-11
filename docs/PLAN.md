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
| 2 Features, offline pipeline, baselines | ✅ Done (2026-12-11) |
| 2b Independent dataset validation | ✅ ULB done; TabFormer / IEEE-CIS adapters ready, awaiting the user's download |
| 3 Streaming path end to end | ✅ Done (2026-12-11); Spark T2 deferred (ADR-0016) |
| 4–8 | Planned |

### Pending verification (carried forward, not yet run)

These items are written and unit-tested, but they have **not** been executed against their real
targets. They are not claimed as results anywhere in the docs. (The migration 0002 integration
tests, pending after Phase 2, ran and passed on 2026-12-11 with Phase 3's integration suite.)

| Item | Why it is pending | How to close it |
|---|---|---|
| TabFormer evaluation (Phase 2b) | The dataset is a manual download under IBM's terms | `riskpulse external prepare tabformer && riskpulse external run tabformer` |
| IEEE-CIS evaluation (Phase 2b) | Needs the user to accept Kaggle's competition rules; the project never uses anyone's Kaggle credentials | Same commands with `ieee_cis` |
| Phase 3 integration suite in CI (11 tests: parity, duplicate delivery, crash recovery, DLQ, degraded mode, persistence) | Passed locally against the dev stack on 2026-12-11; nothing has been pushed, so CI has not run it | The next push runs it in the integration job |

Public-dataset runs are **evaluations of the frozen Phase 2 protocol**, not tuning rounds. Their
results do not feed back into Phase 2 model choices.

## Cross-cutting tracks (every phase contributes)

| Track | Rule | Reference |
|---|---|---|
| **Replay safety** | Every new state mutation ships with a duplicate-delivery test | [ADR-0006](adr/0006-replay-safety.md) |
| **Observability** | Every new component exports RED metrics and `build_info`, and appears on a provisioned dashboard before it counts as done | [ADR-0008](adr/0008-observability.md) |
| **Model versioning and rollback** | From Phase 2 on, every trained model is an immutable bundle with a model card. The file registry (content-hashed bundles, stages, atomic rollback) exists since Phase 2; hot reload in serving lands in Phase 5, automatic rollback in Phase 6 | [ADR-0007](adr/0007-model-versioning-and-rollback.md) |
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

## Phase 2 — Feature spec, offline features, baseline models ✅

What was built, and where it departs from the original plan:

- `features/spec.py`: 34 features (T0 8, T1 20, T2 6) and every semantic parameter,
  hashed into `FEATURE_SPEC_VERSION`.
- `features/engine.py`: the **reference engine is the executable specification**
  ([ADR-0009](adr/0009-feature-semantics-and-point-in-time-correctness.md)). Backfill replays
  history through it, so point-in-time correctness holds by construction. *Change from
  plan:* the backfill is this engine, not Spark. Spark would have been a second
  implementation to keep equivalent, and there is no JDK and no memory headroom on the host.
  The online path is parity-tested against the engine instead (Phase 3: bit for bit;
  the Spark T2 job was deferred, ADR-0016).
- T3 profile features are deferred (moved from Phase 3 to Phase 6, alongside the Spark
  batch jobs). The baselines show T0+T1+T2 already saturate most scenarios.
- `LabelEvent.merchant_id` (additive contract change plus migration 0002) enables the
  merchant chargeback-rate feature.
- Temporal protocol with label cutoff and maturity
  ([ADR-0010](adr/0010-temporal-validation-and-label-maturity.md)); metrics, operating points
  and card-cluster bootstrap ([ADR-0011](adr/0011-evaluation-methodology.md)); calibration by
  temporal cross-fit ([ADR-0012](adr/0012-probability-calibration.md)).
- Model zoo: prior, amount-only LR, expert rules, LR, random forest, HGB (with T0 / T0+T1 tier
  ablations), isolation forest. Ablations: oracle labels and a naive random split.
- File model registry: content-hashed bundles, model cards, stages, atomic rollback,
  feature-spec compatibility check (ADR-0007, CLI `riskpulse models ...`).

| Exit criterion | Result |
|---|---|
| Reproducible report | ✅ `make features baselines` regenerates [reports/phase2/simulator/REPORT.md](../reports/phase2/simulator/REPORT.md) (re-run gives identical metrics) |
| Point-in-time correctness and leakage tests | ✅ future-perturbation property test, staleness boundary, label-visibility and dedupe tests |
| GBM meets target or the gap is understood | ✅ HGB test PR-AUC **0.648 [0.597, 0.694]** on eventual labels (0.905 against ground truth), recall **91.3 %** at a realised FPR of 0.97 % (target 1 %). The gap to ground truth is understood: unreported fraud counts as false positives and friendly fraud is unpredictable |
| Problem not too easy | ✅ PR-AUC well below 1; mimicry is detected at 8 % by LR and 67 % by HGB; rules reach 0.29 |
| Python reference matches Spark | ↪ superseded in Phase 3: the online path (Lua T1, T2 aggregator) matches the reference bit for bit; Spark T2 deferred (ADR-0016) |

Findings worth carrying forward:
- **Champion selection is noisy.** On validation PR-AUC, LR, RF and HGB are within 0.007
  (about 1,000 positives). The pre-registered rule picked LR, which is the weakest of the
  three on test at the 0.1 % operating point (recall 0.78 against 0.84). From Phase 4, the
  promotion gate uses validation recall at the decline-FPR operating point with a paired
  bootstrap. This change is made *after* seeing these results, and is recorded here as such.
- **T2 adds little on this simulator** (HGB 0.648 with T2 against 0.652 without, within the
  CI) but lifts mimicry (0.61 → 0.67) and ring (0.95 → 0.97) recall.
- **Calibration under immature labels** underpredicts by about 9 % (ADR-0010).
- **Isotonic ties** cost HGB 0.015 PR-AUC relative to its raw score (ADR-0012).
- **Single-row scikit-learn inference is overhead-bound.** HGB takes 12.5 ms p50 per row
  with default OpenMP threads and about 0.8 ms with one thread (docs/BENCHMARKS.md).
  Phase 3 pins scorer threads and batches micro-batches from the consumer.

## Phase 2b — Independent dataset validation ✅ (ULB) / ready (TabFormer, IEEE-CIS)

[ADR-0013](adr/0013-public-dataset-validation.md). A dataset registry records licence,
citation and a pinned SHA-256. Data stays under `data/external/` and is never committed.

| Dataset | Status | Result |
|---|---|---|
| ULB credit card (OpenML 1597) | ✅ run | HGB PR-AUC **0.818 [0.733, 0.904]**, RF 0.794, LR 0.684, IF 0.040; time-blind split 0.904. Same family ranking and same direction of split optimism as the simulator ([report](../reports/phase2b/ulb/REPORT.md)) |
| IBM TabFormer | adapter + tests | needs a manual download: `riskpulse external prepare tabformer` then `riskpulse external run tabformer` |
| IEEE-CIS | adapter + tests | needs Kaggle rules acceptance by the user; same commands with `ieee_cis` |

What holds beyond the simulator: gradient boosting > random forest > linear > unsupervised;
time-blind evaluation inflates PR-AUC by about 0.1; Platt calibration after a temporal
split gives ECE ≤ 0.0003. What does not transfer: absolute PR-AUC (it depends on
the label definition and prevalence of each dataset).

## Phase 3 — Streaming path, end to end ✅ (Spark deferred; see below)

As built ([ADR-0016](adr/0016-online-feature-path.md), [ADR-0017](adr/0017-scoring-worker-delivery-and-degradation.md)):

- ✅ **T1 Redis Lua script**: de-dup, snapshot and update in one atomic call, with hash-tagged
  keys namespaced by spec version. Bit-exact with the reference: Python sends the
  transcendental values, Lua does only arithmetic.
- ✅ **T2 snapshot aggregator** (replaces the planned Spark job): spec v2 puts T2 on a 5 s
  event-time grid. Per-entity versions, watermark, retention and late-event accounting.
  Checkpoint plus positions; restarts re-publish identical versions.
- ✅ **Scoring worker**:
  - micro-batches, one pipelined Redis round trip per batch, one single-threaded model call;
  - flush then synchronous commit (at-least-once with idempotent effects);
  - DLQ, circuit breaker with a T0-only degraded model, graceful shutdown,
    cooperative-sticky rebalancing.
- ✅ **Persistence writer**: Kafka to Cassandra. Prepared concurrent upserts, retries with
  backoff, commit after the write.
- ✅ **Promotion policy fixed before any v2 test evaluation** ([ADR-0015](adr/0015-model-promotion-policy.md)).
  The v2 run selected **logreg** (tied with HGB within the bootstrap noise, and cheaper),
  with `hgb_t0` as the degraded model.
- ✅ **Parity**: all 34 features online equal the reference **bit for bit** (about 19.5k
  transactions).
- ✅ **Replay safety**: a duplicate-delivery property test, a crash-before-commit test, DLQ and
  degraded-mode tests, all against live Kafka and Redis.
- ✅ **Observability**: scorer, T2 and persistence metrics; Grafana dashboard
  `RiskPulse · Scoring, T2 and persistence`; Prometheus targets 9110–9112.
- ✅ **Benchmarks**: pipeline (`bench_scoring.py`) and end to end (`bench_stream.py`). Results
  are in [BENCHMARKS.md](BENCHMARKS.md#phase-3-streaming-path).
- ⏸ **Spark Structured Streaming T2**: deferred (ADR-0016). Spark keeps the batch role in
  Phase 6.
- ⏸ **`make demo`**: the pieces are `make up`, then `make t2`, `make score`, `make persist`
  and `make sim-stream` in separate terminals. A single orchestrated target waits for the
  Phase 5 container images of the services.

### Findings and limitations

- **Time-compressed replays make T2 stale in event time.** A replay at thousands of
  transactions per second runs the simulator's clock thousands of times faster than real
  time, so milliseconds of aggregator lag become minutes of event time. The benchmarks report
  the compression factor next to the share of exact reads (see BENCHMARKS).
- **Batches during a Redis outage do not update T1 state.** Velocity features undercount for
  cards active during the outage until a replay rebuilds them.
- **One aggregator instance.** Sharding T2 by entity is Phase 7 work. The watermark is a
  single key.
- **TTLs are wall-clock**; features use event time. A replay older than the TTLs is a
  documented rebuild (ADR-0006).
- **Redis memory is sized by the de-dup window**: about 300 B per transaction for 24 h plus
  about 1 KB per active card. The development cap of 192 MB holds about 500k transactions
  of de-dup state; production sizing is in ARCHITECTURE §7.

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
