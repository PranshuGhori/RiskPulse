# RiskPulse — System Architecture

Status: **v1.1**. Phases 0–1 are implemented; later sections are the agreed design. · Last updated 2026-12-10

The design decisions are recorded as ADRs in [`docs/adr/`](adr/README.md). Where an ADR and this document disagree, the more recent ADR wins.

RiskPulse is a real-time fraud detection platform for payment-card transactions. It simulates
a transaction stream, scores every transaction as it happens, stores history, watches its own
models for drift, and retrains them. This document sets out the design and the reasons behind
each major choice. The phased build order is in [PLAN.md](PLAN.md).

---

## 1. Goals, non-goals, constraints

**Goals**

1. Score every transaction within an authorization-style latency budget, with a measurable
   p50/p99.
2. Detect both *known* fraud patterns (supervised models) and *novel* ones (anomaly detection).
3. Keep training and serving consistent: a feature means the same thing offline and online.
4. Survive component failures without losing transactions and without double-counting state.
5. Be reproducible: fixed seeds, pinned dependencies, versioned data and models.
6. Run end to end on one laptop, and deploy the model tier to AWS SageMaker.

**Non-goals:** integrating with a real card network, PCI-DSS compliance, multi-region
replication, and an analyst case-management UI. A thin read API is enough for the last one.

**Constraints that shape the design**

| Constraint | Consequence |
|---|---|
| Development machine: Apple M3, 8 cores, **8 GB RAM** | The full stack must fit in about 5.5 GB of Docker memory. Every service runs single-node and memory-tuned, and Docker Compose profiles let you start only what you need (§12). |
| Card authorizations are synchronous. The merchant waits about 100 ms for the whole network round trip. | Scoring has to finish in single-digit milliseconds. Nothing slow (Spark, Cassandra, a remote endpoint) can be on the synchronous path by default. |
| Fraud labels arrive late (chargebacks take days to weeks). | Drift monitoring can't depend on labels alone. The simulator models label delay explicitly. |
| Extreme class imbalance (about 0.3–1% fraud) | ROC-AUC and accuracy are misleading. PR-AUC and recall at a fixed false-positive rate (FPR) are the primary metrics. |

---

## 2. Architecture overview

The design is **Kappa-style**: Kafka is the system of record for events, and every consumer
can rebuild its state by replaying it. Batch work (training and backfills) reads historical
data from Cassandra rather than a separate batch pipeline.

```mermaid
flowchart LR
    SIM[Transaction simulator<br/>agent-based, seeded] -->|txn.raw<br/>key=card_id| K[(Kafka · KRaft)]
    SIM -->|txn.labels<br/>delayed chargebacks| K

    K -->|consumer group: scorer| SC[Scoring workers<br/>Python + C++ native core]
    SC <-->|T1 state: atomic Lua<br/>read+update per card| R[(Redis<br/>online features)]
    SC -->|txn.scored| K

    K -->|txn.raw, txn.labels| SP[Spark Structured Streaming<br/>windowed aggregates]
    SP -->|T2 features, foreachBatch| R

    K -->|txn.raw, txn.scored, txn.labels| PW[Persistence writer]
    PW --> C[(Cassandra<br/>history, scores, labels)]

    API[FastAPI<br/>POST /v1/score · history · model info] --> SC
    API --> C

    K -->|txn.scored, txn.labels| MON[Drift monitor]
    MON -->|metrics| PROM[Prometheus / Grafana]
    MON -->|trigger| RT[Retraining pipeline<br/>Spark batch → sklearn + TF]
    C --> RT
    RT -->|champion/challenger gate| REG[(Model registry)]
    REG -->|hot reload| SC
    REG -.->|optional backend| SM[AWS SageMaker<br/>training jobs + endpoint]
```

**This diagram is the target design.** Five parts differ as built:
- T2 is a Python aggregator, not Spark streaming;
- C++ runs the model only, not feature assembly;
- `/v1/score` is not built;
- retraining runs per decision day, not on monitor triggers;
- training reads Parquet, not Cassandra.

[WALKTHROUGH §1](WALKTHROUGH.md#built-vs-designed) has the as-built diagram, with the ADR or
open issue for each difference.

### Event flow for a single transaction

1. The simulator produces a `TransactionEvent` to `txn.raw`, keyed by `card_id`.
2. A scoring worker consumes it and validates the schema. Bad messages go to `txn.dlq`.
3. One Redis round trip runs a Lua script that, atomically for this card, de-duplicates by
   `txn_id`, reads the card's T1 state, updates it with this transaction, and returns it. The
   same pipeline also fetches the T2 aggregates for the merchant, device and IP.
4. The C++ core assembles the feature vector and runs the model ensemble.
5. The decision policy maps the calibrated score to APPROVE, REVIEW or DECLINE. A small rules
   layer runs first.
6. The worker produces a `ScoredTransaction` (score, decision, model version, feature
   snapshot) to `txn.scored`, then commits the Kafka offset.
7. Off the hot path, the persistence writer saves the transaction and its score to Cassandra,
   Spark updates the windowed aggregates, and the monitor updates its drift statistics.

### Kafka topics

| Topic | Key | Partitions (local) | Retention | Purpose |
|---|---|---|---|---|
| `txn.raw` | `card_id` | 12 | 7 days | Source of truth for transactions |
| `txn.scored` | `txn_id` | 12 | 7 days | Decisions plus the feature snapshot used |
| `txn.labels` | `txn_id` | 3 | 30 days | Delayed fraud labels (chargebacks) |
| `txn.dlq` | — | 1 | 30 days | Poison or invalid messages, with the error attached |

**Why key by `card_id`:** Kafka keeps order within a partition. Keying by card means all of a
card's transactions go to one partition and one worker, in order. That is what makes the
per-card velocity state (T1) consistent without distributed locks. The partition count caps
consumer parallelism, so it is set high enough (12) to scale out without repartitioning.
Hot keys aren't a concern, because one card does not generate high throughput.

**Message format:** JSON validated by Pydantic models, with a `schema_version` field, and
`orjson` for speed. *Trade-off:* Avro or Protobuf with a Schema Registry would enforce
compatibility at the broker and produce smaller messages, but it adds a container (about
512 MB) and tooling. The event schemas live in a single module and have contract tests, so
the migration path stays open.

---

## 3. Transaction simulator

**Decision:** build an **agent-based simulator** rather than replaying a public dataset.

The best-known public dataset (the Kaggle/ULB credit-card set) contains only anonymized PCA
components. It has no card, merchant, device or location entities, so velocity, geography
and device features can't be built from it, and those features are the substance of real
fraud detection. PaySim and Sparkov showed that generating transactions from simulated
customer behaviour works, and RiskPulse takes the same approach:

- **Entities:** customers (home location, income tier, spending profile by merchant
  category, active-hours distribution), cards, devices, IPs, and merchants (MCC, location,
  risk tier).
- **Legitimate behaviour:** a non-homogeneous Poisson process per customer (daily and weekly
  seasonality), amounts drawn per category (log-normal), mostly local, occasional travel.
- **Fraud scenarios**, each with its own signature:
  - *Card testing:* bursts of tiny charges at online merchants, followed by a large charge.
  - *Account takeover:* new device and IP, geographic jump, high amount.
  - *Stolen card / impossible travel:* card-present at two places too far apart for the time
    between them.
  - *Compromised merchant:* many cards seen at one merchant later defraud elsewhere.
  - *Fraud ring:* a few devices or IPs shared across many unrelated cards.
  - *Friendly fraud:* normal-looking transactions labelled fraud. This is label noise, so the
    task is not trivially separable.
- **Label delay:** fraud labels are emitted to `txn.labels` after a sampled delay of 1–30
  days (compressed in simulated time).
- **Controllable drift:** a scenario schedule changes fraud mix, spending seasonality, or
  introduces a new attack type part-way through the run. This tests the monitor.
- **Reproducibility:** a single seed drives every random draw. The same seed produces the same
  output in batch mode (Parquet) and in streaming mode (Kafka at a target rate).

*Risk:* metrics measured on synthetic data partly reflect how hard the simulator is. This is
mitigated by overlapping distributions, label noise, fraudsters who imitate their victims, and
by **always reporting the baselines next to the best model**.

**Leakage controls** (implemented and tested, [ADR-0005](adr/0005-simulator-and-external-validation.md)):
device and IP ids are made opaque with a seeded 64-bit bijection, so fraud's separate id
range leaks nothing. Legitimate customers also churn devices and use one-off devices, so
"new device" is a signal, not the label. Labels exist only in a separate stream.

**Independent validation (Phase 2b):** the same training and evaluation harness also runs on
public datasets produced independently of this simulator. IBM TabFormer, an independent
synthetic generator with entities and timestamps, tests the full feature pipeline.
IEEE-CIS and ULB (real, anonymised) test the model and evaluation level. Results are
reported per dataset and never pooled.

---

## 4. Feature design (the central problem)

Features fall into four tiers by **where they are computed** and **how fresh they are**:

| Tier | Computed by | Freshness | Examples |
|---|---|---|---|
| **T0 request** | Scorer, from the event alone | Exact | log amount, cyclical hour and day-of-week, MCC, channel, card-present, cross-border |
| **T1 synchronous state** (card-scoped) | Scorer through an atomic Redis Lua script | Exact as of the card's previous transaction (features are read, then the current transaction is applied) | Count and spend per card over 10 min, 1 h and 24 h; sub-$5 probe count; distinct merchants in 1 h; seconds since the last transaction; distance and implied speed from the last location and from the card's centroid; new device / merchant / country for the card; amount z-score against the card's running mean and variance (Welford); hour-of-day deviation |
| **T2 streaming aggregates** | Snapshot aggregator → Redis ([ADR-0016](adr/0016-online-feature-path.md)); Spark deferred | Read from the 5 s snapshot grid, 5–10 s behind (spec v2: snapshot `floor((t−5 s)/5 s)·5 s`), identical offline and online | Distinct cards per device and per IP (24 h); merchant volume (1 h); card count and spend over 7 days; merchant chargeback rate over 30 days (smoothed, from labels as they arrive) |
| **T3 profile** | Spark batch, nightly | Hours | Customer tenure, spending mix by category, typical active hours |

**Why split T1 from T2, and why Spark doesn't compute velocity features:** card-testing and
account-takeover attacks play out within seconds, so a velocity feature that lags by one
micro-batch misses the burst it is meant to catch. Spark Structured Streaming's default
micro-batch engine adds latency on the order of seconds. Spark 4.1 introduced a
millisecond-latency *Real-Time Mode*, but the open-source guide limits it to stateless,
map-like queries. These windowed aggregations are stateful, so T2 stays on micro-batch. The
per-event, card-scoped state is therefore computed **in the scorer itself** (T1), and a
separate aggregator handles the cross-entity, longer-window aggregates (T2), where a few
seconds of lag doesn't matter.

**Phase 3 change ([ADR-0016](adr/0016-online-feature-path.md)):** T2 is produced by a Python
*snapshot aggregator* that reuses the reference engine's `T2State`, not by Spark. T2 values
are defined on a fixed 5 s event-time grid, so an asynchronous aggregator can publish them
exactly, and online equals offline bit for bit. Spark keeps the batch role (retraining
extracts, Phase 6). A Structured Streaming implementation of the same snapshot contract is
optional future work, and the parity tests are its acceptance criteria. This departs from the
original stack because of correctness (exact parity) and the shared 3.9 GB Docker VM.

*Alternative considered:* Apache Flink computes stateful per-event features with low latency
and would merge T1 and T2 into one engine. It isn't in the required stack. Keeping T1 in the
scorer also means scoring depends only on Redis and keeps working when Spark is down (§10).

*Alternative considered (T1 state):* keep T1 state in the worker's own memory, as Kafka
Streams does, and rebuild it from a changelog topic. That saves one network round trip
(about 100–300 µs locally), but a rebalance means restoring state, which adds code and makes
failover slower. **Decision:** Redis is the source of truth for T1, with one pipelined round
trip per transaction.

**Redis key layout.** T1 keys use Redis Cluster hash tags (`{c:<card_id>}`), so a Lua script
touches a single slot and the design scales to Redis Cluster unchanged. The partition key,
the hash tag, and the scope of T1 state are all the card, by design.

**Training/serving consistency.** This is the most common source of silent failure in fraud
ML. Four mechanisms prevent it:

1. **A single feature spec** (`features/spec.py`): name, tier, kind and default for every
   feature, plus every window and parameter, hashed into `FEATURE_SPEC_VERSION`. The vector
   layout used by Python, C++ and the models comes from it.
2. **Point-in-time backfill by replay** ([ADR-0009](adr/0009-feature-semantics-and-point-in-time-correctness.md)):
   the reference engine (`features/engine.py`) *is* the specification. Backfill replays
   history through it in canonical order, so every transaction's features come from the state
   before it. T2 reads the same 5 s snapshot grid as the online aggregator (spec v2). There
   are no hand-written as-of joins.
3. **Feature logging:** every scored transaction stores the feature vector it was scored
   with. Retraining on an unchanged feature set uses these logged vectors, which removes skew
   by construction. Backfill is needed only for new features.
4. **Parity tests in CI:** a fixed event sequence is replayed through the online path (Redis
   Lua T1 and the T2 aggregator) and the reference engine. Every one of the 34 features must
   match **bit for bit**, with no tolerance (measured: about 19.5k transactions, 0 mismatches).
   C++ is property-tested (Hypothesis) against the Python reference implementation.

---

## 5. Models

| Model | Library | Role |
|---|---|---|
| Logistic regression (scaled, one-hot MCC, sample-weighted) | scikit-learn | Interpretable lower bound for performance |
| `HistGradientBoostingClassifier` | scikit-learn | Main supervised model, strong on tabular data |
| Isolation Forest | scikit-learn | Unsupervised anomaly baseline |
| Expert rules, amount-only LR, prior, random forest | scikit-learn / Python | Phase 2 reference points: each step's gain is attributable |
| Deep tabular classifier (MLP with an MCC embedding; a hashed-merchant embedding was not built, [ADR-0018](adr/0018-deep-models-ensemble-and-decision-rules.md)) | TensorFlow / Keras | Learns interactions and categorical structure |
| Autoencoder trained on legitimate traffic only | TensorFlow / Keras | Reconstruction error as a **novelty** score, for fraud the labels haven't covered |
| Stacker (logistic regression over GBM logit, DNN logit, log AE error) | scikit-learn | Combined, **calibrated** probability. Judged out of fold: stacker and calibrator are cross-fitted on validation halves |

- **Imbalance:** class weights, plus optional negative down-sampling with weight correction.
  **Not SMOTE.** Synthetic points interpolated between temporal and velocity features don't
  correspond to real behaviour, and oversampling distorts calibration.
- **Validation:** **out-of-time split with a label cutoff**
  ([ADR-0010](adr/0010-temporal-validation-and-label-maturity.md)): burn-in days 0–6, train
  7–27, validation 28–34, a gap week, and test 42–55. Train and validation see only labels
  that arrived before day 42 (training time). A random split leaks future behaviour into
  training and inflates every metric (measured: PR-AUC 0.76 against 0.65). The stacker is fit
  on the validation fold, never the training fold.
- **Decision policy:** two thresholds (review, decline) chosen on validation to meet an FPR
  budget, for example a decline FPR ≤ 0.1% and a review FPR ≤ 1%. A small explicit rules
  layer handles hard cases such as implied travel speed above 1,000 km/h. Real systems combine
  rules and models, and rules give a safe fallback. As built (ADR-0018 §5), rules only
  escalate to REVIEW. They spend the review budget, because the review threshold is chosen
  jointly with them. A rule ships only if it does not lower validation recall at that
  budget, and rules never run in degraded mode.
- **Metrics** ([ADR-0011](adr/0011-evaluation-methodology.md), card-cluster bootstrap 95% CIs):
  PR-AUC (average precision), recall at FPR 0.1/0.5/1%, *realised* FPR and recall at
  thresholds fixed on validation, precision at an alert budget, adaptive ECE, Brier, and
  **dollar-weighted recall** (the share of fraud *amount* caught). Calibration:
  [ADR-0012](adr/0012-probability-calibration.md).
- **TensorFlow on the hot path:** calling Keras `model.predict` costs milliseconds per call
  in overhead alone. TF is used to *train*. The trained weights live in the registry bundle
  as NumPy arrays, and a NumPy forward pass serves them (Phase 4): the scorer never imports
  TF, which is tested. The same weights feed the C++ engine (Phase 5). A SavedModel is
  exported for the SageMaker path (Phase 7). Parity tests check the exported models against
  TF outputs.

---

## 6. C++ native component (`rp_native`)

*As built in Phase 5 ([ADR-0019](adr/0019-native-inference-engine.md)); the original design
below was re-scoped there.*

A C++20 inference engine, built with **CMake**, bound to Python with **pybind11** and
packaged with **scikit-build-core** as the optional `riskpulse-native` distribution
(`native/`). It covers **model inference, from the feature vector to the calibrated
probability**:

1. **Trees:** the exported `HistGradientBoosting` node tables, including categorical bitsets
   and missing-value routing, summed in scikit-learn's order. Scores are bit-exact.
2. **Linear:** the logistic-regression pipeline (one-hot plus a float32 standard scaler).
3. **Dense networks:** the Phase 4 MLP (embeddings, standardizer, layers) and the
   autoencoder's reconstruction error, accumulated in the reference's order.
4. **Stacker and calibrator:** the logistic stacker, Platt, and isotonic (`np.interp`
   semantics).

The engine is **compiled from the bundle at load time** into a checksummed, bounds-checked
blob, never stored in the registry. The scorer serves it only after a **load-time
self-check** against the Python reference on 1,024 deterministic probe rows (engine
`auto`/`native`/`python`). The decision policy stays in Python. Batch calls release the
GIL; the build uses `-O3 -ffp-contract=off` without `-ffast-math`.

*Re-scoped:* **feature assembly** stays in Python and Redis Lua (T1 is one atomic Lua
script; ADR-0016). A second C++ implementation would duplicate the bit-exact online/offline
parity surface for a share of latency the Phase 3 stage timings show is small. Random forest,
isolation forest and the rule models stay on the reference path. **ONNX Runtime/Treelite**
are deferred as a reference point: neither covers the calibrated stack as one model.

*pybind11 vs nanobind:* nanobind has lower per-call overhead, while pybind11 is more mature.
The binding layer is thin, and the benchmark measures its cost separately (`Engine.predict`
through the binding, against the standalone C++ harness).

---

## 7. Storage

### Redis (online features and serving state)

All keys are prefixed `rp:<feature-spec-version>:`, so two spec versions never share state
(as implemented in Phase 3, [ADR-0016](adr/0016-online-feature-path.md)).

| Key | Type | Contents | TTL |
|---|---|---|---|
| `t1:{c:<card>}` | string (msgpack) | The card's complete T1 state: windowed events, last transaction and location, Welford moments, hour histogram, seen devices / merchants / countries. Exact doubles. 413 B mean measured (Phase 8, simulator cards) | 30 days idle |
| `seen:{c:<card>}:<txn_id>` | string | De-duplication marker **holding the snapshot returned to the first delivery**, written in the same Lua call. 297 B mean measured | 24 h by default (`redis.dedupe_window_s`, [ADR-0031](adr/0031-dedupe-window-and-redis-capacity.md)) |
| `dec:{c:<card>}:<txn_id>` | string (binary, 92 B) | **Decision memo**: score, decision, model, `scored_at`, the six T2 values. Written (`SET NX`) after scoring and before the record is produced; returned by the Lua script on a redelivery so the first decision is re-emitted ([ADR-0032](adr/0032-immutable-decision-of-record.md)). 208 B measured | the de-dup window |
| `t2:d:<id>`, `t2:i:<id>`, `t2:m:<id>`, `t2:c7:{c:<card>}` | string (JSON) | Versions `[(snapshot, values)]` of the entity's T2 values, a new one only when the value changes | 35 days |
| `t2:_wm` | string | The aggregator's published watermark (event-time ms); read first, so a read knows whether its snapshot was complete | — |
| ~~`model:champion`~~ | — | *Not built.* Hot reload instead polls the file registry's champion pointer every 2 s (`reload_every_s`, [ADR-0026](adr/0026-retraining-controller-and-automatic-rollback.md)) | — |

*As built:* T1 keeps the per-event window lists of the reference engine (exact windows, not
buckets). That bounds memory by the card's 24 h activity (a few dozen entries for real cards)
and avoids an approximation that would have needed its own parity story. Memory is
noeviction-capped: a full Redis fails writes, which opens the scorer's breaker, instead of
silently dropping state. Until Phase 8 nothing alerted on it, so the "loud" failure was only
visible in logs and in a recall drop. `infra/prometheus/rules/capacity.yml` now alerts on
memory and on the degraded share (ADR-0031). Persistence: AOF `everysec` (at
most about 1 s of state lost on a crash). That state can be rebuilt by replaying Kafka.

### Cassandra (history)

Tables are modelled **around queries**, with time-bucketed partitions so no partition grows
without bound. Abridged; the authoritative schema is the forward-only, checksummed
migrations in `src/riskpulse/storage/migrations/`:

```sql
-- Analyst / API lookup: a card's recent history (0001)
CREATE TABLE transactions_by_card (
  card_id text, month text,                -- partition bounded to one month
  event_ts timestamp, txn_id uuid,
  amount_cents bigint, merchant_id text, mcc int, channel text,
  lat double, lon double, device_id text, ip_address text, ...,
  PRIMARY KEY ((card_id, month), event_ts, txn_id)
) WITH CLUSTERING ORDER BY (event_ts DESC, txn_id ASC)
  AND compaction = {'class': 'TimeWindowCompactionStrategy',
                    'compaction_window_unit': 'DAYS', 'compaction_window_size': 1};

-- Training extracts: time-bounded scans spread over 16 buckets per day (0001)
CREATE TABLE transactions_by_day (
  day date, bucket smallint, event_ts timestamp, txn_id uuid, payload blob,
  PRIMARY KEY ((day, bucket), event_ts, txn_id));

-- Score audit log: every txn.scored record, keyed by its log position (0003, ADR-0032).
-- The first row per txn_id is the decision of record; a replay is a later row.
CREATE TABLE score_log_by_txn (
  txn_id uuid, log_partition int, log_offset bigint,
  scored_at timestamp, score double, decision text, model_version text,
  features list<float>, degraded boolean, replayed boolean, t2_stale_ms bigint, ...,
  PRIMARY KEY (txn_id, log_partition, log_offset));

CREATE TABLE labels_by_txn (txn_id uuid PRIMARY KEY, card_id text, is_fraud boolean,
  source text, label_ts timestamp, merchant_id text);   -- merchant_id: 0002
```

`scores_by_txn` (0001, upsert by `txn_id`) is no longer written: it kept the *last* record
of a redelivered transaction. Its rows are kept.

Every write is **idempotent**, so Kafka's at-least-once delivery causes no duplicates:
transactions and labels are upserts by `txn_id`, and a score row's key is its Kafka
position, so writing the same record twice writes the same row. The writer executes prepared
statements concurrently (no batches) and commits offsets only after all of a batch's writes
succeed. Consistency is configurable (`cassandra.consistency`, default `LOCAL_ONE`;
`LOCAL_QUORUM` with RF = 3 in production).

**Where SQL is used:** Spark SQL in the batch backfill (ADR-0023), and CQL (above) for
Cassandra. The model registry is a directory of hashed bundles with a JSON pointer file
(ADR-0007, [§15](#15-model-versioning-and-rollback)), not a database.

---

## 8. Serving and deployment

- **One scoring core, three callers:** the Kafka scoring worker (streaming), FastAPI
  `POST /v1/score` (synchronous, authorization style), and the SageMaker container
  (`/invocations`). The behaviour is the same in all three.
- **`ModelBackend` interface:** `InProcessBackend` (default, C++ core, no network hop) or
  `SageMakerBackend` (remote endpoint). *Trade-off:* SageMaker provides managed autoscaling,
  production variants for canaries, and Model Monitor, but adds a network round trip (several
  milliseconds or more) and cost. Both are benchmarked. The default for the latency-critical
  path is in-process, with SageMaker for training, the registry, and managed deployment.
- **Hot reload:** workers subscribe to `model.events`, load the new artifacts in the
  background, and swap them in between messages. Rollback is a pointer flip.
- **Shadow mode:** a challenger model scores the same traffic and its results are logged,
  not acted on. This happens before it is promoted.
- **SageMaker (bring your own container):** one Docker image with `serve` (FastAPI on port
  8080, implementing `/ping` and `/invocations`) and `train` entry points; the image is
  pushed to ECR. Spark exports training data to S3 as Parquet. A SageMaker training job
  registers a model package in a Model Package Group, and approving it deploys it to an
  endpoint with production variants. Infrastructure (S3, ECR, IAM roles) is Terraform; jobs
  and endpoints use the SageMaker Python SDK. The container contract is **testable locally
  with no AWS account**. Real deployment needs credentials and costs money, so it runs only
  when explicitly requested.

**As built (Phase 7, [ADR-0029](adr/0029-sagemaker-model-tier.md)); nothing is deployed:**

- **The container serves the model tier.**
  - Callers send spec-versioned feature rows to `POST /invocations` and get, per row, the
    calibrated score, the bundle's decision and the bundle ID.
  - T1/T2 feature computation stays with the caller, because an endpoint has no path to
    Redis.
  - The contract is strict: spec mismatch 409, more than 1,000 rows 413, malformed or
    non-finite 400, wrong content type 415.
- **The artifact is a registry.** `model.tar.gz` (`riskpulse sagemaker package`, with
  deterministic bytes) is loaded through `Registry.load`, so the hash and spec checks run
  before anything is unpickled. A tampered artifact never answers `/ping`.
- **Training is the controller's decision step.** `riskpulse-sagemaker train` runs
  `retraining.controller.step` on a backfill channel; the policy decides inside the job.
- **Governance:**
  - model packages are created `PendingManualApproval`;
  - deploying refuses any package that is not `Approved`;
  - a challenger is a second production variant at a small weight.
- **Every AWS call is printed as a plan** (`riskpulse sagemaker plan-*`). It is sent only
  with `--execute --i-accept-aws-charges`. The calls use boto3 rather than the SageMaker
  SDK, so the planned calls stay literal and testable.
- **Terraform** (`infra/terraform/sagemaker`) covers S3 (versioned, encrypted, private,
  TLS-only), ECR (immutable tags, scan on push) and a least-privilege execution role. It is
  validated in CI and never applied.
- **`ModelBackend`:** `InProcessBackend`, `HttpBackend`, `SageMakerBackend`, all with one
  `score(X)`. The Kafka scorer stays in-process; a remote model tier for it is OI-20.

---

## 9. Monitoring, drift, and retraining

| Signal | Method | Needs labels? |
|---|---|---|
| Operational | Prometheus: latency histograms, throughput, consumer lag, DLQ rate, Redis/Cassandra errors, T2 feature staleness | No |
| Data drift | Population stability index (PSI) per feature against frozen training-time quantile bins (hourly windows; 0.10 warn, 0.25 alert), plus a Kolmogorov–Smirnov (KS) test on key continuous features | No |
| Prediction drift | PSI of the score distribution, and alert or decline rate | No |
| Concept drift | Rolling PR-AUC and recall on **matured** labels (past the label-delay window) | Yes (delayed) |

**Retraining trigger policy:** retrain on a schedule (weekly), **or** when at least *k*
important features have PSI > 0.25 for *n* consecutive hours, **or** when recall on matured
labels drops more than 10% relative to the champion's. A cooldown period stops repeated
retrains (flapping).

**Pipeline:** extract with Spark (logged features plus point-in-time backfill) → train
scikit-learn and TF models → **champion/challenger evaluation on the same most-recent labelled
window** → gates (PR-AUC no worse than the champion minus ε, recall at FPR no worse than the
champion's, C++ latency within budget, parity tests pass) → register → shadow → promote.

**As built (Phase 6, [ADR-0021](adr/0021-drift-detection-and-alerting.md)):**

- **Reference profile.** Every bundle's model card carries a reference profile fitted on
  its validation window: quantile bins with point masses separated, binary and top-20
  categorical bins, score bins, and the decision policy's flag rates.
- **Online monitor.** The scorer keeps a sliding window of the last 50,000 champion rows,
  degraded rows excluded, and updates it after each commit, off the latency path. It exports
  `riskpulse_drift_psi{feature}`, score PSI and the review and decline flag rates against
  the card's.
- **Alerting.** Four Prometheus rules, unit-tested with promtool: PSI > 0.25 pages, PSI > 0.1
  and score PSI > 0.1 open tickets, and a review or decline rate outside 0.8–1.25× its
  reference pages. All of them wait for a full window.
- **Offline report.** `riskpulse monitor drift` gives PSI and KS per day or week, for any
  days the caller may read.
- **Sampling difference.** The hourly windows in the table above became a row-count window,
  so the monitor's sample size does not depend on traffic.
- **Calendar features** are excluded online, because their PSI over less than a period
  measures the window.
- **Spark extract** ([ADR-0023](adr/0023-spark-batch-backfill.md)): entity-partitioned and
  bit-identical to the reference backfill.

**As built (Phase 6b, [ADR-0026](adr/0026-retraining-controller-and-automatic-rollback.md)):**

- **Controller.** `riskpulse retrain step FEATURES --as-of-day D` is one replayable
  decision. It reads only what is observable at *D* and appends its evidence to
  `<registry>/controller.jsonl`.
- **Triggers** (against the serving champion):
  - schedule (7 days);
  - drift: ≥ 2 features or the score with PSI > 0.25 over the last 7 days;
  - performance: review recall < 0.9× or FPR > 1.25× the champion's own reference, on the
    cohort [D−14, D−7) with labels that arrived within 7 days, the same label age on both
    sides (ADR-0025).

  A 3-day cooldown applies after any attempt.
- **Strategies:** `static`, `scheduled`, `triggered`.
- **Training** on a rolling policy-v3 layout anchored at *D*, after a 35-day burn-in
  (OI-10). The same selection, calibration and policy v3 decision as a full run (no
  policy change; ADR-0025).
- **Promotion:**
  - **shadow check:** the challenger and the champion score day *D*−1 through the paired
    canary;
  - **conditional promotion:** only if the champion is still the one judged against.
- **What the triggers mean** (measured in the experiment): the hourly-PSI and "matured
  recall" rows of the table above are the drift and performance triggers. The 10 % relative
  recall drop is measured at a fixed 7-day label age.

Note that not all drift is harmful: a seasonal change in spending shifts feature
distributions without hurting accuracy. The simulator's drift schedule includes both benign
drift and a new attack type, so the policy can be checked for both false alarms and missed
alarms.

**Orchestration:** locally, a small Python controller (an explicit state machine running in
its own container). Airflow would need about 1.5 GB of RAM, which the laptop budget can't
spare. On AWS, SageMaker Pipelines. The pipeline steps are plain functions, so either
orchestrator can call them.

---

## 10. Fault tolerance

| Failure | Behaviour |
|---|---|
| A scoring worker crashes | The consumer group rebalances, and uncommitted offsets are reprocessed. The Lua de-duplication makes T1 updates idempotent, and the decision memo makes the redelivered record identical to the first ([ADR-0032](adr/0032-immutable-decision-of-record.md)). Cassandra appends it as a later row of the score log. |
| Redis is unavailable | A circuit breaker opens. Scoring continues on T0 features with defaults and a **degraded-mode model** trained on T0 features only. Output is flagged `degraded=true`. |
| The T2 aggregator is down or lagging | T2 reads fall back to the newest published snapshot. Each decision records `t2_stale_ms`, and reads are counted exact / stale / overrun. The aggregator resumes from its checkpoint (state + Kafka positions) and re-publishes identical versions. Scoring is unaffected. |
| Cassandra is unavailable | The persistence writer stops consuming (backpressure), and Kafka keeps the data for 7 days, so it replays on recovery. **Cassandra is not on the scoring path.** |
| Malformed message | Sent to `txn.dlq` with the error, and counted in metrics. |
| A new model fails to load or fails validation | Workers keep the current model and report the failure. |
| Broker restart or coordinator move | Producers retry (idempotent). A synchronous offset commit retries the transient coordinator and transport errors for up to 30 s (`kafka_util.commit_sync`), so workers ride through a restart instead of exiting. Found by the chaos suite. |
| Broker loss (production) | RF = 3, `min.insync.replicas=2`, and producers use `acks=all` with idempotence. Locally, RF = 1 (documented). |

**Delivery semantics:** at-least-once delivery with idempotent sinks, chosen over Kafka's
exactly-once transactions. Kafka EOS covers only Kafka-to-Kafka flows. Redis and Cassandra
would still need idempotent writes, so idempotency is the simpler and complete guarantee.
The T2 aggregator checkpoints its state with its Kafka positions; replayed snapshots are
byte-identical, so its Redis writes are idempotent. Scorer details are in
[ADR-0017](adr/0017-scoring-worker-delivery-and-degradation.md).

### Replay safety

See [ADR-0006](adr/0006-replay-safety.md) and [ADR-0032](adr/0032-immutable-decision-of-record.md).
- **Inputs are stable.** Every event has a stable `txn_id` (the simulator generates
  deterministic ids, so a restarted producer re-sends identical events). Features use
  **event time**, never wall-clock time.
- **T1 is exact on replay.** The T1 Lua script de-duplicates on `txn_id` *and stores the
  card-state snapshot it returned* (the state before the transaction). A replayed event gets
  back the same snapshot, hence the same T0 and T1 features, instead of double-counting.
- **The decision is re-emitted, not recomputed.** T2 is re-read on a redelivery, and the
  champion may have changed in between (Phase 8 finding,
  [ADR-0006 amendment](adr/0006-replay-safety.md#amendment-2026-12-12-phase-8-chaos-finding-what-a-replay-returns)).
  So, before producing a record, the scorer stores a **decision memo** next to the de-dup
  key, and the Lua script returns it on a redelivery. The redelivered record is the first
  one again (score, decision, model, features), flagged `replayed: true`.
- **The first decision is never overwritten.** Cassandra's `score_log_by_txn` appends every
  `txn.scored` record keyed by its log position, so the first row is the decision of record.
  The bake guard skips `replayed` records.
- **Bounds.** T2 writes are idempotent (versioned by snapshot). Replays older than the
  de-dup window (24 h by default, `redis.dedupe_window_s`,
  [ADR-0031](adr/0031-dedupe-window-and-redis-capacity.md)) are a documented state rebuild:
  they are re-scored, and the score log still holds the first decision.

Chaos tests (`make chaos`, Phase 8) kill a scorer or the T2 aggregator, or restart the
broker or Redis, mid-stream, and check the invariants: no transaction lost, T0+T1 equal the
reference, nothing over-counted and, since ADR-0032, every redelivered record identical to
its first. Runs: [Phase 8](../reports/phase8/chaos.json),
[final](../reports/final/chaos.json).
Spark and Cassandra faults are **not exercised**. Spark is not on the online path. The
persistence writer's retry and backpressure on a Cassandra outage are implemented but
untested (LIMITATIONS); its idempotent upserts are integration-tested.

---

## 11. Engineering targets

These are *targets to be validated*, not results. Measured numbers go into
`docs/BENCHMARKS.md` together with the hardware, the configuration, and the commit.

| Metric | Target | Measured by | Status (latest; simulator) |
|---|---|---|---|
| PR-AUC, out-of-time test set | ≥ 0.85, reported alongside each baseline | Evaluation harness | Phase 4 ensemble champion: **0.945** against ground truth; **0.685** [0.631, 0.731] against operator-visible labels (Phase 2 HGB: 0.905 / 0.648). The target was written without distinguishing the two. The gap is label noise and unreported fraud, not ranking ([ADR-0010](adr/0010-temporal-validation-and-label-maturity.md)) |
| Fraud recall at 1% FPR | ≥ 0.85 | Evaluation harness | ⚠️ Phase 4 ensemble: 0.930 recall, but at a realised FPR of **1.18 %**, over the 1 % budget, caused by autoencoder input drift (open issue OI-6 in PLAN.md). Phase 2 HGB: 0.913 at 0.97 % |
| FPR at the decline threshold | ≤ 0.5% | Evaluation harness | ✅ Phase 4 ensemble: 0.073 % realised at the 0.1 % decline threshold (recall 0.843; Phase 2 HGB 0.079 %, recall 0.816) |
| `rp_native` inference, one transaction (feature assembly re-scoped out, ADR-0019) | p99 ≤ 50 µs | `benchmarks/bench_inference.py` (`rp_bench`) | ✅ Phase 5, ensemble champion: **13.6 µs** p99, 11.0 µs p50 (C++, median of 3 runs); serving call from Python 17.3 µs p99, 104× the Python reference |
| In-process scoring, including the Redis round trip | p50 ≤ 1 ms, p99 ≤ 5 ms | `benchmarks/bench_scoring.py` | ✅ Final (v3 HGB champion, native engine, **including the decision-memo write** of ADR-0032): p50 **0.404 ms**, p99 **0.987 ms**, median of 3 runs; the memo is 0.13 ms of it. Phase 5 (spec-v2 ensemble, no memo): p50 0.386 ms, p99 1.29 ms (OI-7 closed). Python path: p50 2.25 ms in Phase 4 (missed) |
| `POST /v1/score` over HTTP | p99 ≤ 15 ms at 500 requests/s | Load test | **Not built**. Phase 5b (OI-8) stays deferred, because the Phase 8 brief rules out new scope. Nearest evidence: the Phase 7 model container's `/invocations`, batch 1, precomputed features, sequential: p99 0.79–1.47 ms ([backends.json](../reports/phase7/backends.json)). That covers neither feature assembly nor 500 requests/s |
| Sustained streaming throughput (laptop) | ≥ 5,000 transactions/s with consumer lag bounded | `benchmarks/bench_stream.py` | ⚠️ Not established, and not re-run since the decision memo added a round trip per micro-batch. Phase 8: 3 runs, 2 scorers, the v3 HGB champion on the native engine, 300k events each. Every run scored all 299,935 transactions with 0 lost and 0 degraded. Throughput **4,985 / 4,808 / 4,991** per second: the middle run fell behind, so lag was not bounded there. End-to-end p99 **795 / 5,756 / 1,199 ms** (median 1.2 s), p50 37 / 1,660 / 146 ms. Host about 5.3 GB into swap (OI-1). Phase 3 (logreg, Python): 5,029/s, p99 842 ms |
| No transaction lost and nothing double counted under faults (§10) | 0 lost; T0+T1 equal the reference; no over-count; a redelivery re-emits the first record | `make chaos` | ✅ Phase 8 and final: scorer SIGKILL, T2 SIGKILL, broker restart and Redis restart mid-stream, 15,780 transactions each. 0 lost, 0 T0/T1 mismatches, 0 over-counted. Final runs: **33 of 33** redeliveries (three scorer-kill runs) identical to their first record, T2 included ([ADR-0032](adr/0032-immutable-decision-of-record.md); [chaos.json](../reports/final/chaos.json)). In Phase 8, before the memo, T2 differed in 16 of 16 ([Phase 8 run](../reports/phase8/chaos.json)) |

---

## 12. Local resource budget (measured)

Measured on 2026-12-10 ([ADR-0003](adr/0003-local-infrastructure.md)). The development
machine (M3, 8 GB) was **already about 6 GB into swap** before anything started. Docker
Desktop has 3.8 GiB, and about 1.3 GB of that is used by another project's containers. The
first budget (about 5.5 GB) didn't fit, so the stack was re-budgeted:

| Service | Limit | Measured idle | Measured under load | Profile |
|---|---|---|---|---|
| Kafka 4.4 (KRaft, 384 MB heap) | 768 MB | 370 MB | 600 MB (300k-event burst) | `core` |
| Redis 8.2 (`maxmemory 192mb`) | 256 MB | 18 MB | 157 MB after 300k transactions; **full at 192 MB** within a run when earlier runs' de-dup keys are still live ([ADR-0031](adr/0031-dedupe-window-and-redis-capacity.md)) | `core` |
| Cassandra 5.0 (512 MB heap) | 1.5 GB | 1.07 GB | 1.14 GB | `core` |
| Prometheus, Grafana, 2 exporters | 576 MB | 145 MB | — | `observability` |
| Simulator, T2 aggregator, scorer, persistence writer (containers; Phase 5 `make demo`) | 384 + **768** + 384 + 384 MB | — | 235, 66, 180, 149 MB (demo, ~350/s, clean stack). Phase 8 at 5,000/s: T2 375–417 MB, scorers 153–182 MB. T2 replaying a 2.26M-event backlog: at least 481 MB (OI-9; the limit was raised from 512 MB) | `app` |
| Spark (local[2]) | 1.5 GB | — | — | `stream` (deferred, [ADR-0016](adr/0016-online-feature-path.md)) |

`core` uses about **1.45 GB** when idle. The full integration suite runs on GitHub's hosted
runners (16 GB), so verification doesn't depend on laptop headroom. Benchmarks on this
machine are affected by swapping, and every published number says so.

## 13. Technology choices and versions

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.12 (`uv`, lockfile) | Full-stack import smoke test passed in Phase 0 ([ADR-0002](adr/0002-python-version-and-dependencies.md)) and is re-run weekly in CI |
| Streaming | Apache Kafka 4.4 (KRaft, no ZooKeeper) | Topic auto-creation is disabled; topics are declared in code |
| Kafka client | `confluent-kafka` (librdkafka) | Much higher throughput than `kafka-python` |
| Stream processing | Apache Spark 4.3 (PySpark) Structured Streaming plus batch | Runs in Docker, which supplies the JDK |
| Online store | Redis 8.2 | Lua, hash tags, `noeviction` |
| History | Apache Cassandra 5.0 (5.0.9 measured) | Time-window compaction; driver execution profiles |
| ML | scikit-learn 1.10, TensorFlow 2.22 / Keras 3, NumPy 2.5, pandas 3.1 | Optional `ml` extra |
| Native | C++20, pybind11, scikit-build-core, CMake | |
| API | FastAPI + Uvicorn (uvloop) | |
| Cloud | AWS SageMaker, ECR, S3; Terraform | |
| Quality | pytest, Hypothesis, Testcontainers, ruff, mypy, pre-commit, GitHub Actions | |

---

## 14. Observability

See [ADR-0008](adr/0008-observability.md). Prometheus metrics follow one naming scheme
(`riskpulse_<component>_<what>_<unit>`) and share one latency bucket layout, from 50 µs to
5 s. Every process exports `riskpulse_build_info`. Logs are structured (`structlog`), in JSON
when deployed. The Grafana dashboards are provisioned from the repository
(`infra/grafana/dashboards/`). OpenTelemetry tracing is added in Phase 5, with the trace
context propagated in Kafka headers. Model health (feature PSI, score drift, label-matured
recall) uses the same metrics and alerting path as system health. Initial SLOs: in-process
scoring p99 ≤ 5 ms, end-to-end freshness p99 ≤ 1 s, and ≥ 99.9% of transactions scored
without degradation.

## 15. Model versioning and rollback

See [ADR-0007](adr/0007-model-versioning-and-rollback.md). Model versions are immutable
bundles whose names include their content hash. Each carries a model card with full lineage:
dataset fingerprint, feature-spec version, git SHA, hyperparameters and metrics.
Promotion moves a version through `candidate → shadow → champion` behind gates (offline
metrics on the same matured-label window, parity tests, latency, and shadow PSI). The
serving pointer changes atomically and every change is audited. **Rollback is a pointer
flip** to the previous champion, hot-reloaded within seconds. During the post-promotion
bake period it happens automatically when a guardrail is breached. Scorers refuse to load a
model whose feature-spec version doesn't match their own.

**As built (Phase 6b, [ADR-0026](adr/0026-retraining-controller-and-automatic-rollback.md)):**

- **Registry.** Every mutation holds an exclusive file lock. Promotions and rollbacks can be
  conditional on the champion the caller saw, and rollback refuses a target from another
  feature spec. A bake (`baking` → `passed` | `rolled_back`) is opened by every champion
  promotion and never by a rollback.
- **Bake guard** (`riskpulse models guard`, one per registry):
  - it reads `txn.scored`, re-scores the baking champion's rows with the previous
    champion on the recorded features, and compares review and decline flag rates
    (band 0.5–2.0, from 50,000 rows);
  - on a breach it rolls back, conditional on the champion still being the one it
    watched.

  The guardrail is paired rather than profile-based, so benign drift that moves both models
  is not a fault.
- **Scorers follow the pointer** between batches (`--reload-every`, 2 s). They load and
  self-check the new pair before the swap, and keep serving the old pair if the load
  fails.
- **Registries and backfills per feature spec:**
  - `models/registry` (spec v2) and `data/features/default` are kept as they were. The
    spec-v3 dev registry is `models/registry-v3`;
  - `riskpulse models check` says whether the running code can serve a registry
    (champion, degraded and rollback target);
  - a backfill refuses to overwrite another spec's output.

## 16. Repository layout

```
RiskPulse/                    # as built (final); docs/WALKTHROUGH.md tours it file by file
├── pyproject.toml / uv.lock  # extras: ml, deep, native, spark, aws
├── src/riskpulse/
│   ├── cli.py                # every command (`riskpulse --help`)
│   ├── config/               # typed settings (pydantic-settings, RISKPULSE_* env vars)
│   ├── schemas/              # event contracts (Pydantic), versioned
│   ├── simulator/            # agent-based generator, fraud scenarios, drift, pacing, sinks
│   ├── features/             # feature spec, reference engine (executable spec), backfill,
│   │                         #   entity-partitioned plan and its Spark backfill (ADR-0023)
│   ├── online/               # T1 Lua + client, T2 aggregator, Kafka scorer, decision memo,
│   │                         #   persistence writer, Redis namespace inventory/purge
│   ├── storage/migrations/   # Cassandra CQL migrations
│   ├── infra/                # topic and keyspace bootstrap
│   ├── ml/                   # data, metrics, calibration, model zoo, ensemble, native
│   │                         #   engine bridge, decision policy, promotion gates, registry
│   ├── external/             # public-dataset registry and adapters (Phase 2b)
│   ├── monitoring/           # reference profiles, PSI/KS, sliding drift window (ADR-0021)
│   ├── observability/        # structured logging, Prometheus metrics
│   ├── retraining/           # controller, canary, bake guard (v1, anchored v2), faults,
│   │                         #   drift experiment, v4 validation (ADR-0026..0030)
│   └── serving/              # model-tier HTTP contract and backends; SageMaker entry points
│                             #   and planned AWS calls (Phase 7, ADR-0029). No /v1/score (OI-8)
├── native/                   # rp_native: C++ engine, pybind11 binding, CMake, tests, bench
├── infra/                    # docker-compose, Redis/Kafka config, Prometheus rules + promtool
│                             #   tests, Grafana; terraform/sagemaker (validated, never applied)
├── configs/simulator/        # dataset and experiment configs (exp* are hash-locked)
├── benchmarks/               # bench_* scripts; results/ holds every raw run
├── scripts/                  # verify_records.py (pre-registration hashes, ledger), replays
├── reports/                  # committed results per phase; evaluation_ledger.jsonl (append-only)
├── tests/{unit,integration,chaos}  # integration: RISKPULSE_INTEGRATION=1; chaos: RISKPULSE_CHAOS=1
└── docs/                     # ARCHITECTURE, PLAN, BENCHMARKS, LIMITATIONS, WALKTHROUGH, adr/
```
