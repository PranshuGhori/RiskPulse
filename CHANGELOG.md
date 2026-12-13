# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **Final stabilization: immutable decision of record** (ADR-0032, closes OI-22).
  - **Decision memo** (`online/memo.py`, 92 B): written `SET NX` next to the de-dup key
    after scoring and before produce. The T1 Lua script returns it on redelivery in the same
    round trip, and the scorer re-emits the first record unchanged except
    `replayed: true`, whatever T2 or the champion now say.
  - **`score_log_by_txn`** (migration `0003_score_log.cql`): every `txn.scored` record,
    keyed by its log position, never overwritten. `persist.decision_of_record()` reads the
    first row.
  - **Metrics:** `riskpulse_scorer_replays_total{decision_source="memo"|"rescored"}`,
    `riskpulse_scorer_stage_seconds{stage="memo"}` and
    `riskpulse_scorer_errors_total{component="redis_memo"}`.
- **Final stabilization: Redis namespace tooling** (closes OI-23).
  - `riskpulse infra redis-namespaces` lists each namespace: key kinds, newest-write age
    from TTLs, idle time and estimated size.
  - `riskpulse infra purge-namespace` is a dry run by default. It refuses the serving
    namespace, and any namespace written or read within `--min-idle-s`.
  - The retired spec-v2 namespace was removed locally: 400,342 keys
    (`reports/final/redis-purge-spec-v2.json`).
- **`docs/EXPERIMENTS.md`:** every evaluation of held-out data, and the record of the three
  unsuccessful recovery attempts.
- **LIMITATIONS §7:** every unverified performance target. **BENCHMARKS:** a summary table
  and the final-stabilization results (scoring with the memo, 3 runs; chaos with replay
  identity, 33 of 33).
- **Phase 8: policy v4 independent validation** (ADR-0030).
  - Pre-registered and hash-locked before generation, on fresh seed 20261214: the
    `exp8-*` configs and `riskpulse experiment v4-validation` (`make v4-validation`).
  - Results in `reports/phase8/v4-validation/`. **v4 is not adopted:** A1 failed, with no
    promotion on the drift arm. A4 held: guard v2 caught ×2 and ×4.
- **Phase 8: chaos suite** (`make chaos`, `tests/chaos/`): scorer SIGKILL, T2 SIGKILL, broker
  restart and Redis restart, mid-stream.
  - Checks: no transaction lost; T0+T1 equal the reference bit for bit; nothing
    over-counted.
  - Reports replay-consistency per tier to `reports/phase8/chaos.json`.
- **Phase 8: Redis capacity** (ADR-0031).
  - `redis.dedupe_window_s` (`RISKPULSE_REDIS__DEDUPE_WINDOW_S`), default 24 h, unchanged.
  - `infra/prometheus/rules/capacity.yml`: Redis memory at 80 % and 95 % of maxmemory; more
    than 1 % of transactions degraded. promtool-tested.
- **Phase 8: records verification** (`scripts/verify_records.py`, `make verify-records`, CI
  lint job): every pre-registration manifest, and an append-only evaluation ledger.
- **`bench_stream.py`:** RSS and Redis memory series, RSS slope per process, and end-to-end
  latency per minute.
- **Docs:**
  - `docs/LIMITATIONS.md`, `docs/WALKTHROUGH.md`;
  - ADR-0006 amendment: what a replay returns;
  - BENCHMARKS Phase 8.

### Changed
- **Persistence:** scores are appended to `score_log_by_txn`. `scores_by_txn` (an upsert,
  which kept the *last* record) is no longer written; its rows are kept.
- **The bake guard skips `replayed` records:** each redelivery used to be counted a second
  time.
- **`make chaos`** writes `build/chaos.json` unless `CHAOS_OUT` is set, and refuses to
  overwrite a file under `reports/`. The committed Phase 8 run is no longer at risk.
- **`bench_scoring.py`** times the decision-memo write as part of the scoring path.
- **README** rewritten for publication. Its diagram showed a FastAPI service in front of the
  scorers, which was never built; it now shows the system as built.
- **T2 container memory limit:** 512 MB → 768 MB. Measured peak at least 481 MB replaying a
  backlog (OI-9).
- **ARCHITECTURE, as built:**
  - §2 note;
  - §7 Redis table: measured key sizes; the unbuilt `model:champion` key marked as such;
  - §10 replay semantics;
  - §11 and §12 Phase 8 measurements;
  - §16 repository layout, which listed packages that do not exist.
- **ADR-0028:** the outcome is recorded. Status: rejected as default.

### Fixed
- **Scorers and the persistence writer no longer exit when a broker restarts.**
  - **Symptom:** a synchronous offset commit that met `COORDINATOR_LOAD_IN_PROGRESS` (or
    another transient coordinator or transport error) raised, and the process exited. Found
    by the chaos suite, in which both scorers died.
  - **Fix:** `kafka_util.commit_sync` retries these errors with backoff for up to 30 s, and
    counts each retry in `riskpulse_scorer_errors_total{component="commit_retry"}`.
- **Integration rollback test:** no longer leaks about 8k Redis keys a run (de-dup snapshots
  for 24 h, card state for 30 days). New `redis_namespace` fixture.
- **Chaos harness:** closes its log files.
- **Replay consistency was over-asserted:** a redelivery was required to match the whole
  feature vector. It now checks the T0+T1 guarantee and reports T2 and decision changes
  separately.
- **`bench_scoring.py`** defaulted to the retired spec-v2 registry, which the loader refuses.
  It now defaults to `models/registry-v3`.
- **Docs:** ARCHITECTURE §10 and the walkthrough described the de-dup key as storing the
  feature vector; it stores the card-state snapshot.

- **Phase 7, SageMaker model tier, built and tested locally; nothing deployed** (ADR-0029).
  - The `sagemaker` image target: `serve` answers `/ping` and `/invocations` from a
    packaged registry, hash-checked before unpickling; `train` runs the controller's
    decision step.
  - A strict, spec-versioned JSON contract (`riskpulse.serving`).
  - `ModelBackend`: in-process, HTTP and SageMaker.
  - `riskpulse sagemaker package | serve | plan-train | plan-deploy | plan-teardown`. AWS
    calls are printed as plans; they are sent only with `--execute --i-accept-aws-charges`.
  - Model packages are created `PendingManualApproval`; deploying refuses unapproved
    packages.
  - Terraform for S3, ECR and IAM (`make tf-validate`; never applied).
  - Container contract test (`make sagemaker-contract`), in CI.
  - Backend latency benchmark, loopback only.
- **Policy v4 and guard v2, proposed, not the default** (ADR-0028). Hashed before an
  exploratory replay on burned data (`scripts/policy_v4_replay.py`).
  - G1 passes at the decline *or* review level, and a decline non-inferiority gate is added.
  - Maximum-margin thresholds, plus a G8 decision-robustness gate.
  - `riskpulse models guard --anchored`: an anchored canary.
  - `POLICIES[4]` exists. `POLICY` stays v3 and the guard default stays v1.

### Fixed
- The SageMaker entry point now configures logging from settings: INFO by default, JSON in
  the image. Before, structlog's default printed a debug line on every request.

### Changed
- Every image build names its Dockerfile target (`runtime` or `sagemaker`).
- The `serve` and `aws` extras are added; `httpx2` is a dev dependency, used as Starlette's
  test client.

### Added (Phase 6b)
- **Phase 6b, retraining controller** (ADR-0026). `riskpulse retrain step --as-of-day D`
  makes one replayable decision and logs it to `<registry>/controller.jsonl`:
  - schedule, drift and performance triggers with a cooldown. Performance is measured at a
    fixed 7-day label age, the same on both sides of the comparison (ADR-0025);
  - `static` / `scheduled` / `triggered` strategies;
  - a rolling policy-v3 layout with a 35-day burn-in (OI-10);
  - policy v3 unchanged;
  - a shadow check on day D−1 and a conditional promotion.
- **Automatic rollback** (ADR-0026).
  - A paired canary compares the new champion's review and decline flag rates with the
    previous champion's on the same rows (band 0.5–2.0).
  - `riskpulse models guard` (`make guard`) bakes every promotion from `txn.scored` and rolls
    back on a breach, conditional on the champion it watched.
  - Scorers hot-reload the registry pointer between batches (`--reload-every`, 2 s) and keep
    serving if a new pointer fails to load.
  - An end-to-end integration test runs a broken promotion against live Kafka and Redis: the
    guard rolls it back and the scorer follows the pointer.
- **Registry:**
  - a cross-process file lock;
  - conditional (compare-and-swap) promote and rollback;
  - bake state;
  - rollback refuses a target from another feature spec.
- **Controlled drift experiment** (ADR-0027, pre-registered and hash-checked).
  `make drift-experiment` runs a control and a drift arm of 161 days each (benign holiday
  drift, then a fraud type never seen before), three strategies, and fault injection. It
  writes a report with SVG charts to `reports/phase6b/drift-experiment/`.
  **Result:**
  - detection held (H1–H4);
  - recovery failed under policy v3 (H5): no retrain was promoted (OI-15);
  - the guard caught gross faults at 50,000 rows but passed threshold ×2 and ×4 (OI-16).

  A post-hoc diagnostic, not pre-registered (`scripts/exp6b_posthoc_canary.py`), bakes the
  9 legitimate challengers: all pass.
- **Label audit** (ADR-0025, OI-13): `riskpulse train label-audit` (`make label-audit`)
  - **Models:** rebuilds a run's candidates from their recorded configurations and refuses
    any that do not reproduce the recorded G7 FPRs.
  - **What it measures:** label maturity, plus a split of the operator's false positives into
    legitimate rows, fraud labelled later and fraud never reported.
- `riskpulse models check` (`make models-check`, a prerequisite of `make score`): can this
  code serve a registry?
- `make dev-registry`: the spec-v3 development registry `models/registry-v3`.

### Changed (Phase 6b)
- **Spec-tagged locations, so nothing older is overwritten:**
  - registries and default backfills are kept per feature spec: `models/registry-v3`,
    `data/features/default-v3`, and `data/demo/<spec>` for the demo;
  - the spec-v2 `models/registry`, `data/features/default` and `data/demo` stay as they
    were;
  - `make baselines` and `make models` write `-v3` report directories, never the committed
    spec-v2 records.
- `features backfill` and `features backfill-spark` refuse to replace a backfill built under
  another feature spec.
- `SplitData` carries `label_ts_ms` (`NEVER_LABELLED` when a label never arrives).

### Decided
- **OI-13** (owner, ADR-0025):
  - operator-observable metrics remain the primary promotion criteria;
  - ground truth is a secondary diagnostic;
  - policy v3 is unchanged until the investigation's candidates are taken up by their own
    ADR.

- **Phase 6, drift detection** (ADR-0021).
  - Every registered bundle's card carries a reference profile from its validation window:
    quantile bins with point masses separated, binary and top-20 categorical bins, score
    bins and flag rates.
  - The scorer keeps a sliding 50k-row window of champion inputs, updated after each commit
    (0.29 µs on the scoring path). It exports `riskpulse_drift_psi{feature}`, score PSI and
    flag rates against the card's.
  - Four Prometheus alert rules, unit-tested with promtool (`make alerts-test`, in CI), and a
    Grafana drift row.
  - `riskpulse monitor drift` gives offline PSI and KS by day or week (`make drift-report`).
- **Feature spec v3** (`3-7939b9d7da`, ADR-0022). `card_age_days` and `card_log_txn_count`
  are removed: both grow without bound with observation time (OI-6). The evidence comes from
  unburned days only (`scripts/drift_spec_v2_evidence.py`,
  `reports/phase6/drift/`). The change is transform-only; T1 state and the Lua script are
  unchanged.
- **Spark batch backfill** (ADR-0023).
  - `riskpulse features backfill-spark` partitions by entity (card, merchant with its labels,
    device, IP) and replays each group with the reference engine itself.
  - Its output is bit-identical to the reference backfill: on 4,465,717 rows (default) and
    6,114,697 rows (fresh-v3), checked by `riskpulse features compare` or `--check-against`.
  - `Dockerfile.spark` (JRE 17), `make spark-image`, `spark-test` and `backfill-spark`, and a
    CI `spark` job. The single-process `replay_partitioned` tests the plan without a JVM.
- **Fresh-holdout evaluation under policy v3** (ADR-0024), pre-registered and hash-checked.
  - The run: a new seed, 77 days, opened once, with its own registry.
  - **No champion was promoted.** The tied leaders (ensemble, MLP) fail G7 at decline
    (1.51×, 1.49×), and G7's verdict matched the realised label-based test outcome for all
    five candidates. On ground truth, the decline excess is mostly unreported fraud (OI-13).
- `benchmarks/bench_drift.py`, with the Phase 6 benchmarks in BENCHMARKS.md.

### Changed
- **Breaking: spec v2 data and bundles are incompatible with v3 code.** `load_split` refuses
  a backfill built under another feature spec (columns are read by name, so an older file
  would otherwise load silently minus the removed columns). Re-run `make features` and
  training. Phase 2–5 records stay valid as v2 results.
- `first_selection` keeps every candidate's gates in its record when nothing is promotable.
- The shared `features_dir` test fixture moved to `tests/unit/conftest.py` (session scope).

### Fixed
- The drift binning merged a point mass with every value below it, which hid shifts under
  a cap. Point masses now get their own bin, and there is a test for it.
- The backfill comparison loaded both files whole and was killed at 3 GB on 6.1M rows. It
  now streams day by day and is tested against a one-ulp change.

- **Phase 5, native inference engine `rp_native`** (ADR-0019, contract fixed before
  measurement): C++20 engine for HGB trees, the logreg pipeline, the MLP and autoencoder
  forward passes, the stacker, and Platt/isotonic calibration. pybind11 binding with the GIL
  released; optional `riskpulse-native` distribution (`uv sync --extra native`). The engine is
  compiled from each bundle at load time into a checksummed, bounds-checked blob (never
  stored). The scorer serves it only after a 1,024-row self-check against the Python
  reference (`RISKPULSE_SCORING__ENGINE=auto|native|python`; `auto` falls back to Python).
  Metrics `riskpulse_scorer_engine_info` and `riskpulse_scorer_native_parity_max_abs_diff`,
  and a Grafana panel. `riskpulse models export-native | parity`. Parity on all 557,877
  validation rows: trees bit-exact, ensemble max |Δp| 5.2e-5 with the 9 rows over 1e-5 all
  explained by the isotonic step. C++ tests under ASan/UBSan, including 20,000 fuzzed blobs
  (`make native-test`, new CI job).
- **Reproducible inference benchmarks** (`make bench-inference`): Python reference against
  the native scorer, the binding and a standalone C++ harness (`rp_bench`); single row and
  batches 1–1,024; 3 runs, median and spread, on validation rows only. Ensemble champion:
  C++ p99 **13.6 µs** (target 50 µs), serving call 104× faster than Python. `bench_scoring
  --engine`: one transaction including Redis, p50 **0.386 ms** / p99 **1.29 ms** over 3 runs,
  which **closes OI-7** (target 1 ms / 5 ms; Phase 4: 2.25 ms).
- **Promotion policy v3** (ADR-0020, `3-3657b0aef2`, fixed before any v3 evaluation): G6
  single-transaction latency on the serving engine (p50 ≤ 0.5 ms, p99 ≤ 2.0 ms) and G7
  threshold stability (realised as-of FPR in a window a week after validation ≤ 1.25× the
  budget at review and decline, fail-closed below 100k legitimate rows). The data layout
  needs 77 days. v3 applies only to datasets with no burned window, so it is first used in
  the OI-6 fresh-seed run. `--policy 2` reproduces Phase 4 (`2-c6f3f8672e`).
- **`make demo`** (OI-5): one command trains demo models on their own population into
  `data/demo/registry` (never `models/registry` or the evaluation ledger). It builds the
  image with `rp_native` compiled in the builder stage, starts (as the isolated compose
  project `riskpulse-demo`, never touching the development stack's data) Kafka, Redis, Cassandra,
  Prometheus, Grafana and the containerised simulator (unseen population), T2 aggregator,
  scorer and persistence writer, waits for scored traffic, and prints a summary from
  Prometheus (`riskpulse demo status`, `make demo-status`, `make demo-down`).
- Open issues OI-8 (Phase 5b: serving API, tracing, hot reload) and OI-9 (T2 aggregator
  memory when replaying a large backlog without a checkpoint, found while building the
  demo).

- **Phase 4, deep models and ensemble** (ADR-0018, pre-registered before any network was
  trained on simulator data): TensorFlow embeddings-plus-MLP classifier (3-configuration grid:
  weighted BCE, positives ×5, focal), autoencoder trained on as-of legitimate rows only (one
  fixed configuration), and a logistic-regression stacker over hgb, mlp and autoencoder
  scores, fit on validation and judged out of fold (stacker and calibrator cross-fitted on
  validation halves). Networks are served by a NumPy forward pass stored in the bundle;
  scoring never imports TensorFlow (tested), and Keras/NumPy parity is tested to 1e-5.
  Escalation-only decision rules (impossible travel) with a jointly chosen review threshold
  and a pre-declared enablement criterion; `riskpulse_scorer_rule_escalations_total`.
  Held-out attack type (novelty) ablation, with an FPR-matched view, re-runnable alone and
  checked for reproducibility (`riskpulse train novelty`). `riskpulse train baselines
  --deep`, `make models`. Result: the ensemble passed gates G1–G5 and replaced logreg as
  champion. Measured costs and issues, recorded as open issues OI-6 and OI-7: a 1.18 %
  review FPR on test against a 1 % budget (drift in `card_age_days` through the
  autoencoder), and an in-process p50 of 2.25 ms against the 1 ms target.
- **Open-issue register** in PLAN.md (OI-1 to OI-7): latency tail, real-time T2 freshness,
  public datasets, CI verification, `make demo`, threshold stability, ensemble latency.
- **Phase 3, streaming path:** online T1 as one atomic Redis Lua script per transaction
  (de-dup, snapshot, update; bit-exact with the reference engine); T2 snapshot aggregator with
  event-time watermark, per-entity versions, retention, late-event accounting and checkpointed
  recovery; scoring worker (micro-batched, one pipelined Redis round trip per batch,
  flush-then-commit at-least-once, DLQ, circuit breaker with a T0-only degraded model,
  graceful shutdown); Cassandra persistence writer with retries and backpressure; CLI
  `stream score | t2 | persist`; Grafana dashboard and Prometheus targets for the new
  services; online/offline parity, duplicate-delivery property, crash-recovery, DLQ,
  degraded-mode and persistence integration tests; pipeline (`bench_scoring`) and end-to-end
  (`bench_stream`) benchmarks. ADRs 0016 and 0017.
- **Model promotion policy** (ADR-0015, `POLICY_VERSION 1-d3635ad681`), fixed before any v2
  test evaluation: paired card-cluster bootstrap, cost-ordered first selection, challenge
  gates, single-thread serving gate, decision written before the test set is opened, and an
  evaluation ledger that marks burned test sets. The registry gains a `DEGRADED` stage.
- **Phase 2, features and baselines:** feature spec (34 features over T0/T1/T2, content-hashed
  `FEATURE_SPEC_VERSION`); reference feature engine as the executable specification with
  point-in-time semantics, T2 staleness and replay-safe dedupe; replay backfill; temporal
  splits with label cutoff and maturity; metrics (tie-aware PR-AUC, operating points fixed on
  validation, adaptive ECE, card-cluster bootstrap CIs); calibration chosen by temporal
  cross-fit; baseline zoo with tier, oracle-label and naive-split ablations; file model
  registry with content-hashed bundles, stages and atomic rollback; CLI `features`, `train`,
  `models`; component benchmarks for the feature engine and model inference. ADRs 0009–0012
  and 0014.
- **Phase 2b, external validation:** public-dataset registry (licence, citation, pinned
  SHA-256); ULB credit-card benchmark from OpenML; TabFormer and IEEE-CIS adapters to the
  canonical layout, tested on synthetic fixtures; CLI `external`. ADR-0013.
- **Phase 0, foundations:** `uv` project pinned to Python 3.12 (full-stack import smoke test
  passed); typed settings; structured logging; Prometheus metric conventions; Docker Compose
  stack (Kafka 4.4 KRaft, Redis 8.2, Cassandra 5.0, plus an observability profile) with
  measured memory limits; idempotent topic provisioning and checksummed CQL migrations; CI
  (lint, strict mypy, unit tests with a coverage gate, integration tests against live
  services, image build), CodeQL, Dependabot, and image release to GHCR with SBOM and
  provenance.
- **Phase 1, simulator:** agent-based transaction simulator with five fraud scenarios plus
  friendly-fraud label noise, merchant breaches feeding a stolen-card pool, delayed
  chargeback labels, and configurable drift phases. Deterministic Parquet datasets with a
  content-hash manifest. Kafka streaming in event-time order with an idempotent producer,
  pacing and resume. Versioned event contracts (`TransactionEvent`, `LabelEvent`,
  `ScoredTransaction`).

### Changed
- `rp_native` tree evaluation uses 24-byte nodes and lockstep walks. Ensemble batch
  throughput went from 58k to 110k rows/s and single-row C++ p99 from 22.5 to 13.6 µs, with
  outputs bitwise identical. The small degraded model became ~13 % slower per row; this is
  recorded in ADR-0019.
- Service image: the builder stage installs g++ and builds `--extra native`; the runtime
  stage gains no compiler. CI's unit and integration jobs install the native extra.
- The `make models` and `make baselines` targets pin `--policy 2` (reproducing Phase 4).
- Promotion policy version 2 (`POLICY_MAJOR = 2`): `mlp` and `ensemble` appended to the
  eligible families at the end of the cost order, as ADR-0015 fixed; statistics and gates
  unchanged. The scoring worker decides per batch through the bundle's decision policy.
  The CI unit job installs the `deep` extra.
- **Feature spec v2** (`2-35179eb398`): T2 features read the 5 s snapshot grid
  (`floor((t − 5 s) / 5 s) · 5 s`, staleness 5–10 s) instead of a per-transaction `t − 10 s`
  anchor, so an asynchronous aggregator can serve them exactly (ADR-0016). The Phase 2 report
  stays as the v1 record; v2 results are in `reports/phase3/simulator`.
- **Spark Structured Streaming is deferred** for T2 (ADR-0016); Spark keeps the batch role.
- `ScoredTransaction` gains `t2_stale_ms` and `replayed` (additive). The simulator's Kafka
  records carry a `sent_at_us` header for end-to-end latency measurement.
- `LabelEvent` gains an optional `merchant_id` (additive, backward compatible); Cassandra
  migration 0002 adds the column. The simulator writes it, so dataset fingerprints changed;
  transaction and label contents are otherwise identical.
- Optional extras split: `ml` (scikit-learn ≥ 1.10, installed in CI and the image) and
  `deep` (TensorFlow, Phase 4).

### Fixed
- Logging no longer captures the stderr stream at configuration time. A replaced or closed
  stream (test runners, daemons) made every cached logger fail.
