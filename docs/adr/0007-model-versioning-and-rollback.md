# ADR-0007: Model versioning, promotion and rollback

- **Status:** accepted (design; implemented in Phases 5–6)
- **Date:** 2026-12-10

## Context
Automated retraining (Phase 6) means models change without a person in the loop. Every
deployed model must be traceable to its data and code, and any promotion must be reversible
in seconds.

## Decision

### Immutable, content-addressed versions
A model version is an immutable bundle:

```
models/<name>/<version>/
  model_card.json     # lineage + metrics + gates passed
  artifacts/          # sklearn/TF exports, native tree/weight blobs, calibrator, thresholds
```

`version = <UTC date>-<first 8 hex chars of the bundle's SHA-256>`. Identical inputs give an
identical version, and changed bytes can't be hidden behind an old name.

### Lineage, recorded in every model card
- Training dataset fingerprint (the simulator manifest's `fingerprint`, or an external
  dataset's checksum manifest) and the time window used.
- `feature_spec_version`: the scorer **refuses to load** a model whose feature-spec version
  doesn't match its own feature layout.
- Git SHA, hyperparameters, seeds, and library versions.
- Offline metrics with confidence intervals, measured latency, and the result of every gate.

### Stages and the champion pointer
`candidate → shadow → champion → archived`. The serving pointer is a single key
(`model:champion` in Redis locally, a SageMaker Model Registry approval status on AWS),
changed atomically. Every change is appended to an audit log: who or what, when, from which
version, to which version, and why.

### Promotion gates (all must pass)
1. Offline: PR-AUC no worse than the champion's minus ε, and recall at the FPR budget no
   worse than the champion's, both on the same most recent matured-label window.
2. Online/offline feature parity tests pass for the bundle.
3. Native latency within budget (p99 measured on the bundle itself).
4. Shadow period: score distribution within PSI < 0.1 of the offline expectation; no error
   or latency regression.

### Rollback
- **Manual:** `riskpulse models rollback` sets the pointer back to the previous champion.
  Scorers hot-reload within seconds, with no restart, because the old bundle is still on
  disk (archived bundles are kept for at least N versions).
- **Automatic:** during a post-promotion bake period, guardrails watch the error rate,
  p99 latency, decline rate, and score PSI against the shadow baseline. A breach rolls the
  pointer back and raises an alert.
- Rollback is tested in CI (promote → rollback → assert the previous version is serving)
  and in the Phase 6 drift experiment.

## Alternatives considered
*MLflow Model Registry:* full-featured, but needs a tracking server and database
(memory, ADR-0003) and overlaps with SageMaker Model Registry on AWS. The local registry is a
deliberately small file-plus-SQLite implementation behind the same interface as the
SageMaker-backed one.

## Consequences
Every score in `txn.scored` and Cassandra carries `model_version` and
`feature_spec_version`, so any historical decision can be traced back to the exact model,
data and code that produced it.
