# RiskPulse: an architecture and repository walkthrough

This is a guided route through RiskPulse for someone who wants to understand it deeply. It
explains:
- what the system does;
- how one transaction flows through it;
- how models are made, judged, served and rolled back;
- where each piece lives in the repository.

It also says plainly what is **built**, what is **designed but not built**, and what has
**only been measured on a laptop**. The open problems are in
[LIMITATIONS.md](LIMITATIONS.md).

**Reference documents** (this walkthrough links into them rather than repeating them):
- [ARCHITECTURE.md](ARCHITECTURE.md): the design, section by section;
- [PLAN.md](PLAN.md): phases, status and open issues (OI-n);
- [BENCHMARKS.md](BENCHMARKS.md): every measured number, with its method;
- [adr/](adr/README.md): 32 decision records, each with its context and alternatives.

---

## 0. How to study it

Suggested order, about two days of focused reading:

1. **What and why** (section 1 here, ARCHITECTURE §1–§2): 30 minutes.
2. **One transaction, end to end** (section 2): follow the code in the order given. This
   is the core of the system.
3. **Features** (section 3, ARCHITECTURE §4, ADR-0006, 0009, 0016, 0022). The hardest
   problem in the project: the same feature must be computed identically offline and online,
   without leaking the future.
4. **Models and evaluation** (section 4, ADR-0010, 0011, 0012, 0015, 0018).
5. **Governance** (section 5, ADR-0015, 0020, 0024–0028, 0030): how a model earns the
   right to serve, and how the project avoids fooling itself.
6. **Serving and reliability** (sections 6–7, ADR-0006, 0017, 0019, 0026, 0029, 0031,
   0032).
7. **Run it** (section 10). Change one thing and watch the tests catch it.

---

## 1. What RiskPulse is

**The system:** a real-time card-fraud scoring system. Each card transaction arrives on
Kafka and is scored in milliseconds, using features about the card's recent behaviour.
- **Decisions:** APPROVE, REVIEW (to a human analyst) or DECLINE.
- **Data:** there is no real bank, so an agent-based **simulator** generates the
  transactions, the fraud, and the *delayed, incomplete* fraud labels that a real issuer
  sees.

**Three ideas shape everything:**

1. **One definition of every feature.**
   - `features/engine.py` is the *executable specification*.
   - The online path (Redis + Lua) and the batch path (reference backfill, and Spark) must
     reproduce it **bit for bit**. Tests enforce this.
2. **Labels arrive late, and some never arrive.**
   - Training uses only labels known at the time (`y_asof`).
   - Evaluation uses what an operator eventually sees (`y_eventual`).
   - Simulator ground truth (`y_true`) is only a diagnostic (ADR-0010, ADR-0025).
3. **Decisions about models are pre-registered.**
   - A promotion policy, fixed before seeing the data, decides whether a model may serve.
   - Test data that has been looked at is "burned", and recorded in an append-only ledger.
   - Experiments are hashed before they run (ADR-0015, ADR-0024, ADR-0027, ADR-0030).

### Built vs designed

ARCHITECTURE §2's diagram is the *target* design. What exists today:

```mermaid
flowchart LR
    SIM[Simulator<br/>riskpulse sim stream] -->|txn.raw key=card| K[(Kafka KRaft)]
    SIM -->|txn.labels delayed| K
    K --> SC[Scoring workers<br/>Python + rp_native C++ model engine]
    SC <-->|T1: one Lua call per card txn<br/>T2: snapshot read, same round trip<br/>decision memo before produce| R[(Redis)]
    K --> T2[T2 aggregator<br/>Python service, checkpointed]
    T2 -->|versioned snapshots| R
    SC -->|txn.scored| K
    K --> PW[Persistence writer] -->|history, labels,<br/>append-only score log| C[(Cassandra)]
    SC -->|metrics| P[Prometheus/Grafana<br/>drift alerts]
    REG[(File registry<br/>champion/degraded pointers)] -->|hot reload 2 s| SC
    K -->|txn.scored| G[Bake guard] -->|rollback| REG
    BF[Offline: Parquet → reference backfill / Spark] --> CTRL[Retraining controller<br/>riskpulse retrain step] -->|policy decides| REG
    REG -.->|package, local container only| SM[SageMaker BYOC image<br/>not deployed]
```

**Differences from the design, each recorded:**

| Designed | As built |
|---|---|
| T2 by Spark Structured Streaming | A Python aggregator with checkpoints. Spark is used for the *batch* backfill (ADR-0016, ADR-0023; OI-14) |
| C++ feature assembly | C++ runs the *model* only. Features are assembled in Python, which was fast enough (ADR-0019) |
| `POST /v1/score` decision API | Not built (OI-8). There is a model-tier HTTP contract (`/invocations`, feature rows in) for the SageMaker container (ADR-0029) |
| Drift monitor triggers the retraining pipeline | The drift monitor alerts in Prometheus. The controller is run per decision day (`riskpulse retrain step`) by cron or by hand; no scheduler (OI-18) |
| Training reads history from Cassandra | Training reads Parquet backfills of simulator datasets. Cassandra stores history but nothing reads it back for training yet |

---

## 2. The life of one transaction (online path)

Follow this in the code:

1. **Production.**
   - `simulator/sinks/kafka.py` → `KafkaStreamer` replays the simulation in event-time order.
   - Each `TransactionEvent` (`schemas/events.py`) goes to `txn.raw`, keyed by `card_id`.
   - **Why keyed by card:** all of a card's events land on one partition, in order. Per-card
     state then needs no locks (ARCHITECTURE §2).
2. **Consumption.**
   - `online/scoring.py` → `ScoringWorker` consumes micro-batches. Invalid messages go to
     `txn.dlq` (`online/events.py` validates).
3. **Features, in one Redis round trip** (`online/store.py` → `OnlineFeatureStore.compute`):
   - **T0** comes from the event itself: amount, time of day, merchant category
     (`features/engine.py` → `t0_features`).
   - **T1** is per-card velocity state, kept by one atomic Lua script per transaction
     (`online/t1.py` renders it from the spec's parameters). The script:
     - de-duplicates on `txn_id`;
     - reads and updates the card's state;
     - returns the card's state *before* this transaction, and stores that snapshot. A
       redelivered transaction gets the stored snapshot back and the state is not updated
       again, so its T0+T1 features are identical and nothing is counted twice (ADR-0006).
     - The snapshot is kept for the de-dup window, `redis.dedupe_window_s` (24 h by
       default). It costs about 300 B per transaction, which is what sizes Redis (ADR-0031).
     - On a redelivery the script also returns the transaction's **decision memo**, if
       one was stored (step 6).
     - Python then computes the T1 features from the snapshot with the *same* function the
       offline engine uses (`t1_features`). Only the state transition exists twice: in Lua
       and in Python.
   - **T2** is entity aggregates (device, IP, merchant, 7-day card) published as versioned
     snapshots by the T2 aggregator (`online/aggregator.py`, `online/t2.py`). The scorer
     reads the newest snapshot at or before the event time, and records `t2_stale_ms`.
4. **Model.**
   - `Models` holds the champion and a T0-only **degraded** model, both loaded from the
     registry.
   - `ml/native.py` → `select_engine` runs them in the C++ engine `rp_native` when it
     reproduces the Python model (parity contract |Δp| ≤ 1e-5, ADR-0019). Otherwise the
     Python reference runs.
5. **Decision.** `ml/decision.py` → `DecisionPolicy` holds two thresholds fixed on
   validation data (review, decline), plus escalation-only rules.
6. **Output.**
   - **First** the worker stores a **decision memo** per freshly scored transaction, next to
     its de-dup key (`online/memo.py`, 92 bytes: score, decision, model, `scored_at`, the
     six T2 values). One pipelined round trip, `SET NX` (ADR-0032).
   - **Then** it produces a `ScoredTransaction` to `txn.scored`: score, decision, model
     version, the feature vector, `degraded`, `t2_stale_ms`, `replayed`.
   - **Then** it commits the Kafka offset. This order means at-least-once delivery, made
     safe by idempotency (ADR-0017). A redelivered transaction finds its memo and re-emits
     the first record unchanged, even if T2 or the champion changed in between.
7. **Off the hot path:**
   - `online/persist.py` writes all three topics to Cassandra: transactions and labels as
     upserts by `txn_id`, scores **appended** to `score_log_by_txn`, keyed by their
     position on `txn.scored`. The first row per `txn_id` is the decision of record, and
     nothing overwrites it (ADR-0032);
   - Prometheus scrapes the workers, and the drift monitor in the scorer computes PSI
     against the champion's frozen reference profile (`monitoring/drift.py`, ADR-0021).

**Failure behaviour** (ARCHITECTURE §10; tested in `tests/integration` and `tests/chaos`):
- **Redis down:** a circuit breaker routes batches to the degraded model, flagged
  `degraded=true`.
- **A worker killed:** its partitions move to the others after `session.timeout.ms` (about
  10 s), and the uncommitted events are redelivered.
  - They get the stored T1 snapshot and the decision memo, so the record they produce is
    the first one again, with `replayed: true`.
  - Without a memo (the de-dup window expired, or the first delivery was degraded) the
    transaction is re-scored. The score log still keeps the first record as the decision
    of record.
- **Redis full:** at `maxmemory` (`noeviction`), every T1 call fails, so the breaker sends
  all traffic to the degraded model until memory is freed. This is alerted on
  (ADR-0031).
- **The T2 aggregator down:** scoring continues on stale snapshots.
- **The broker restarted:** producers retry, and offset commits retry the coordinator's
  transient "loading" errors for up to 30 s (`online/kafka_util.py` → `commit_sync`). Before
  the chaos suite found this, both scorers exited on it.

---

## 3. Features: the central problem

- **Spec:** `features/spec.py` lists every feature with its tier and parameters. Its hash is
  `FEATURE_SPEC_VERSION` (currently `3-…`). Models, registries, Redis keys and backfills
  carry it, and a mismatch is refused, never coerced.
- **Reference engine:** `features/engine.py` → `FeatureEngine` processes events in
  event-time order, with labels interleaved by *label* time. Everything else is checked
  against it:
  - **online:** `tests/integration/test_online_parity.py`, bit for bit, including under
    random redelivery (a Hypothesis property);
  - **batch:** `features/backfill.py`, the same engine over Parquet;
  - **Spark:** `features/spark_backfill.py` partitions by entity
    (`features/partitioned.py`). Its parity test asserts identical bytes (ADR-0023).
- **Point-in-time correctness** (ADR-0009): a feature of a transaction at time *t* uses only
  events before *t*. T2 additionally uses only snapshots published before *t*.
- **Spec v3** (ADR-0022) removed two features that grew with card age without bound. They
  made thresholds drift (OI-6).

---

## 4. Models, calibration and evaluation

- **Data and splits** (`ml/data.py`, ADR-0010):
  - temporal splits: train / validation / test windows in event time;
  - a label cutoff: the training target is `y_asof`, what was known at the cutoff;
  - training negatives can be subsampled, with weights `1/rate`.
- **Zoo** (`ml/models.py`, `ml/deep.py`, `ml/ensemble.py`):
  - expert rules, logistic regression, random forest, HistGradientBoosting, and an
    isolation forest;
  - TensorFlow networks (embeddings + MLP, an autoencoder) trained in TF and served as
    NumPy weights;
  - a stacked ensemble.
- **Calibration** (`ml/calibration.py`, ADR-0012): isotonic or Platt, chosen by temporal
  cross-fitting. Isotonic produces *plateaus*, which matter for thresholds (OI-17,
  ADR-0028).
- **Thresholds:** fixed on validation at the FPR budgets: review 1 %, decline 0.1 % of
  legitimate traffic.
- **Metrics** (`ml/metrics.py`, ADR-0011):
  - PR-AUC, recall at a fixed FPR, and log loss;
  - **card-cluster bootstrap** intervals, because transactions of one card are not
    independent.
- **The experiment** (`ml/experiment.py`) trains, selects, calibrates and decides, then
  evaluates the zoo and writes a report. `ml/label_audit.py` measures how label delay and
  missing labels bias operator-visible FPR (ADR-0025).

---

## 5. Governance: how a model earns the right to serve

### The promotion policy (`ml/promotion.py`)

**Versions:** v1 → v2 → v3 → v4. Each version is a frozen dataclass whose hash is its
version string (`policy_version`).
- v2: `2-c6f3f8672e`;
- v3, the **default**: `3-3657b0aef2`;
- v4, **validated, not adopted**: `4-e6d416b55a` (ADR-0030).

**The gates of v3:**
- **G1:** improvement on the primary metric (recall at 0.1 % FPR) with paired-bootstrap
  significance;
- **G2:** review recall not worse;
- **G3:** PR-AUC not worse;
- **G4:** calibration (log-loss ratio);
- **G5:** batch serving check;
- **G6:** single-row latency;
- **G7:** threshold stability. The realised FPR on a later window must stay within 1.25× the
  budget, on operator labels.

**v4** (ADR-0028):
- G1 at the decline *or* review level, Bonferroni-corrected;
- decline non-inferiority (G2b);
- maximum-margin thresholds with a decision-robustness gate (G8);
- guard v2 for rollbacks.

The owner kept the budgets and G7 exactly.

**What happened to v4** (ADR-0030, fresh seed). It is the best case study in the repository
of a pre-registered decision rule doing its job:
- **The fix worked:** v4's G1 change did what it was designed to do. The day-147 challenger
  passed G1 through the review route, with +0.098 review recall.
- **The kept margins held:** it then failed G2b and G3 by about half a point each, and G7
  blocked the next decision.
- **The rule decided:** it promoted nothing, so A1 failed, so v4 was not adopted. Nobody
  tuned a margin afterwards to make it pass.

Read ADR-0030's results section next to its pre-registered prefix.

### The registry (`ml/registry.py`, ADR-0007)

- **Bundles** are immutable, and named by the SHA-256 of their model bytes.
- **Pointers:** `champion` and `degraded` are pointers, changed atomically under a file lock
  with compare-and-swap.
- **Load checks:** `Registry.load` checks the hash and the feature spec *before* unpickling.
- **Rollback** is a pointer move.

### The retraining controller (`retraining/controller.py`, ADR-0026)

`step(features, registry, day)` makes one replayable decision:
1. evaluate the triggers: schedule, input drift, and performance at a fixed label age;
2. train the candidates on a rolling layout;
3. apply the policy;
4. a shadow check on day D−1;
5. promote conditionally.

Every decision is logged to `<registry>/controller.jsonl`.

### The bake guard (`retraining/guard.py`, `canary.py`, `anchored.py`)

After a promotion, the guard compares the new champion's flag rates with the previous
champion's on the same live rows, and rolls back on a breach.
- **Guard v1:** the paired band [0.5, 2.0].
- **Guard v2:** also anchors each model to its own validation flag rates. Proposed.

### Experiments and the ledger

| ADR | Experiment | Outcome |
|---|---|---|
| 0024 | Fresh-holdout run under v3 | No model promoted |
| 0027 | Controlled drift experiment | Detection held; recovery failed under v3 (OI-15) |
| 0028 | v4 counterfactual replay on burned data | Exploratory; decides nothing |
| 0030 | v4's independent validation | A fresh seed; adoption only if A1–A4 hold |

`reports/evaluation_ledger.jsonl` records every opening of a test set, and is append-only.
The pre-registrations are hashed in `reports/*/preregistration-*.sha256`.

---

## 6. Serving

- **`rp_native`** (`native/`, ADR-0019): a C++20 inference engine with a pybind11 binding,
  covering trees, linear models and MLPs.
  - Compiled from a loaded bundle, and used only if it passes parity on probe rows.
  - Tested in C++ under ASan and UBSan.
- **Hot reload:** scorers poll the registry pointer every 2 s between batches. A pointer
  that fails to load is ignored, and the old pair keeps serving.
- **The SageMaker model tier** (`serving/`, ADR-0029): the `sagemaker` Docker target,
  built and tested locally, **never deployed**.
  - `serve` answers `/ping` and `/invocations` with a strict, spec-versioned JSON contract.
  - `train` runs the controller's step.
  - Every AWS call is printed as a plan and sent only with
    `--execute --i-accept-aws-charges`.
  - Terraform in `infra/terraform/sagemaker` is validated, never applied.
- **Backends** (`serving/backend.py`): in-process, HTTP and SageMaker share one interface.
  The Kafka scorer stays in-process. Loopback HTTP costs 15–40× the single-row time
  (BENCHMARKS, Phase 7).

---

## 7. Reliability and delivery semantics

- **Delivery:** at-least-once, with idempotent sinks everywhere. Kafka exactly-once covers
  only Kafka-to-Kafka flows, which would not cover Redis or Cassandra (ARCHITECTURE §10).
- **Replay safety** (ADR-0006):
  - deterministic `txn_id`s;
  - features in event time;
  - Lua de-duplication that stores the first delivery's state snapshot, so T0+T1 are exact
    on replay;
  - a decision memo written before the record is produced, so a replay re-emits the first
    decision. T2 and the model may have changed in between (ADR-0032; the ADR-0006
    amendment records why it was needed);
  - versioned T2 snapshots;
  - upserts by `txn_id` for transactions and labels, an append-only score log for
    decisions.
- **Tests that kill things:**
  - `tests/integration/test_stream_recovery.py`: a crash between the state update and the
    commit; poison messages; a Redis outage;
  - `tests/integration/test_rollback.py`: a bad promotion rolled back live;
  - `tests/chaos/test_chaos.py` (Phase 8): SIGKILL a scorer or the T2 aggregator, and
    restart the broker or Redis, mid-stream. It checks that no transaction is lost, that
    every non-degraded transaction's T0+T1 features match the reference, and that nothing is
    over-counted. Since ADR-0032 it also requires every redelivered record to equal its first
    record in every field but `replayed`. Phase 8 run: `reports/phase8/chaos.json`; final
    run: `reports/final/chaos.json`.

---

## 8. Observability

- **Logs:** structlog JSON (`observability/logging.py`).
- **Metrics:** Prometheus, named per ADR-0008 (`online/metrics.py`).
- **Dashboards:** Grafana, in `infra/grafana`.
- **Alerts:**
  - drift (ADR-0021);
  - capacity: Redis memory, and the degraded-scoring share (ADR-0031).

  All are Prometheus rules with promtool unit tests (`infra/prometheus`,
  `make alerts-test`). No Alertmanager routes them yet (OI-24).
- **`make demo`:** a live summary of the running stack.
- **Not built:** tracing (OpenTelemetry), part of OI-8.

---

## 9. Repository tour

| Path | What it holds | Start with |
|---|---|---|
| `src/riskpulse/simulator/` | Agent-based world: population, legitimate behaviour, fraud scenarios, label delays, drift; Parquet and Kafka sinks | `engine.py`, `fraud.py`, [SIMULATOR.md](SIMULATOR.md) |
| `src/riskpulse/schemas/` | Versioned event contracts (Pydantic) | `events.py` |
| `src/riskpulse/features/` | Spec, reference engine, backfill, Spark backfill | `spec.py`, `engine.py` |
| `src/riskpulse/online/` | Redis store, T1 Lua, T2 aggregator, scoring worker, persistence writer | `scoring.py`, `store.py` |
| `src/riskpulse/ml/` | Splits, models, calibration, decision policy, metrics, experiment, promotion, registry, native bridge | `promotion.py`, `registry.py`, `experiment.py` |
| `src/riskpulse/monitoring/` | PSI/KS drift, reference profiles, sliding window | `drift.py` |
| `src/riskpulse/retraining/` | Controller, canaries, bake guard, faults, drift experiment, v4 validation | `controller.py`, `guard.py` |
| `src/riskpulse/serving/` | Model-tier HTTP contract, backends, SageMaker entry points and AWS plans | `contract.py`, `aws.py` |
| `src/riskpulse/external/` | Public dataset adapters (ULB run; TabFormer, IEEE-CIS ready) | `registry.py` |
| `src/riskpulse/storage/` | Forward-only, checksummed CQL migrations | `migrations/` |
| `src/riskpulse/cli.py` | Every command (`riskpulse --help`) | |
| `native/` | `rp_native`: C++ engine, binding, CMake, C++ tests, benchmark | `native/README.md` |
| `infra/` | Compose (profiles `core`, `observability`, `app`), Prometheus, Grafana, Redis config, Terraform | `docker-compose.yml` |
| `configs/` | Simulator and experiment configs; each experiment's arms are hashed | `simulator/*.yaml` |
| `benchmarks/` | Every benchmark script; results in `benchmarks/results/` or `reports/` | `bench_stream.py` |
| `scripts/` | Records verification (pre-registration hashes, append-only ledger; in CI), and one-off analyses kept for reproducibility | `verify_records.py`, `policy_v4_replay.py` |
| `tests/unit` | About 300 tests; coverage gate 85 % | |
| `tests/integration` | Against a live stack (`make up`; `RISKPULSE_INTEGRATION=1`) | |
| `tests/chaos` | Process kills and restarts (`make chaos`) | |
| `reports/` | Committed experiment reports, the ledger, pre-registration hashes | `evaluation_ledger.jsonl` |
| `data/`, `models/`, `build/` | Generated datasets, registries, packages; **gitignored** | |
| `docs/` | This file, architecture, plan, benchmarks, limitations, ADRs | |

**CI** (`.github/workflows/ci.yml`), which has never run because nothing has been pushed
(OI-4):
- lint and types;
- unit tests with the `deep` and `native` extras;
- C++ sanitizers;
- Spark parity;
- integration tests against compose;
- image builds and the SageMaker contract;
- Terraform validate.

---

## 10. Running it yourself

```bash
uv sync --inexact --extra ml --extra native --extra serve   # --inexact keeps other extras
make test                      # unit tests, coverage gate
make up                        # Kafka, Redis, Cassandra (PROFILE=core)
make test-integration          # parity, recovery, persistence, rollback
make chaos                     # kills and restarts; writes build/chaos.json
uv run riskpulse infra redis-namespaces   # what is in Redis, per namespace
make demo                      # the whole stack with live scoring and dashboards
make down                      # volumes are kept; `make reset` deletes them
```

Experiments, which are long:
- `make drift-experiment`: ADR-0027, about 40 minutes;
- `make v4-validation`: ADR-0030, about 1 hour;
- `make label-audit`.

Each writes a report under `reports/`.

**Exercises that teach the design:**
1. Change one T1 parameter in `features/spec.py` and run `make test`. The spec version
   changes, and old artifacts are refused.
2. In `test_online_parity.py`, raise the duplicate rate and read why replays never double
   count. Then, in `online/scoring.py`, stop applying the memo's T2 values on replay and
   run `tests/unit/online`: the test that swaps the champion between deliveries fails.
3. Read one `controller.jsonl` decision record from `models/exp6b/…` next to ADR-0027 and
   find which gate blocked it.
4. Run `riskpulse sagemaker plan-deploy …` and read the planned calls. Nothing is sent.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| T0 / T1 / T2 | Feature tiers: event-only / per-card state in Redis (Lua) / entity aggregates from snapshots |
| `y_asof` / `y_eventual` / `y_true` | Label known at a cutoff (training) / ever reported (operator evaluation) / simulator truth (diagnostic) |
| Burned | A test window whose labels have been looked at. It can report results, never select a model |
| Champion / degraded | The serving model / the T0-only fallback for Redis outages |
| Decision of record | The first `txn.scored` record of a transaction: the decision that was acted on (ADR-0032) |
| Decision memo | The 92-byte record of a decision, stored in Redis before it is produced, so a redelivery re-emits it unchanged |
| Namespace | The prefix `rp:<spec>[/<run>]:` of every Redis key; a new feature spec gets a new one |
| Bake | The period after a promotion when the guard compares flag rates and may roll back |
| Review / decline budget | 1 % / 0.1 % of legitimate traffic flagged |
| G1–G8 | Promotion gates (section 5) |
| Parity | Two implementations giving the same answer: bit for bit for features, |Δp| ≤ 1e-5 for engines |
| OI-n | An open issue in PLAN.md |
