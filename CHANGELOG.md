# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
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
