# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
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
