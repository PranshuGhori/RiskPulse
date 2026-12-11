# ADR-0014: Benchmark taxonomy: component and end-to-end

- **Status:** accepted
- **Date:** 2026-12-11

## Context
The brief asks for inference latency and throughput. A number like "5 µs per prediction"
is true for a batched in-process `predict_proba` call and meaningless as a claim about
the system. The scoring path adds Kafka consumption, Redis round trips, feature
assembly, serialisation and the produce back. Quoting a component number as a system
number is the most common way performance claims mislead.

## Decision
Every performance number is one of three kinds and is labelled as such wherever it appears:

| Kind | Scope | Example | Where measured |
|---|---|---|---|
| **Component** | one function or library call, in process, no I/O | feature engine µs/event; model `predict_proba` single-row and batch | `benchmarks/bench_features.py`, `bench_models.py` |
| **Pipeline (offline)** | a batch job's wall time over a dataset | backfill of 4.47 M events; full experiment | manifests and report JSON |
| **End-to-end (system)** | an event's path through deployed services | Kafka produce → features → score → `txn.scored` | Phase 3 onwards, measured from event timestamps and traces |

Rules:
- Every result file records the host, git SHA, dataset fingerprint and feature spec version.
  Benchmarks take seeds and dataset paths, so a run can be reproduced from the repository.
- Latency is reported as a distribution (p50/p95/p99/p99.9/max), never as a mean alone.
- Single-row latency includes warm-up exclusion and measures exactly one call per sample.
- Component numbers are never used for an SLO. SLOs (ADR-0008) are end-to-end.

## Consequences
- docs/BENCHMARKS.md is organised by kind, so a reader can see which numbers have and
  have not been measured end to end. As of Phase 2, none of the scoring path has.
- Phase 3 must deliver the end-to-end harness before any latency claim about scoring is
  made.
