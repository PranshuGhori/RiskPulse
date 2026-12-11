# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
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
- `LabelEvent` gains an optional `merchant_id` (additive, backward compatible); Cassandra
  migration 0002 adds the column. The simulator writes it, so dataset fingerprints changed;
  transaction and label contents are otherwise identical.
- Optional extras split: `ml` (scikit-learn ≥ 1.10, installed in CI and the image) and
  `deep` (TensorFlow, Phase 4).

### Fixed
- Logging no longer captures the stderr stream at configuration time. A replaced or closed
  stream (test runners, daemons) made every cached logger fail.
