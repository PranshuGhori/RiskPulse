# ADR-0008: Observability: metrics, logs, traces and SLOs

- **Status:** accepted (foundations in Phase 0; extended in every phase)
- **Date:** 2026-12-10

## Decision

### Metrics (Prometheus, pull)
- Naming: `riskpulse_<component>_<what>_<unit>`, with `_total` on counters and base units
  (`_seconds`, `_bytes`). One shared latency histogram layout, from 50 µs to 5 s
  (`observability/metrics.py`), so components can be compared on one dashboard.
- Every process exports `riskpulse_build_info{service,version}`.
- **RED** metrics for every request or event path (rate, errors, duration) and **USE** for
  resources. Infrastructure comes from `redis_exporter` and `kafka_exporter` (consumer lag),
  both in the `observability` profile.
- Already instrumented (Phase 1): simulator events produced, delivered and failed by topic;
  broker acknowledgement latency; and simulated clock position.

### Logs
Structured (`structlog`): JSON in deployed environments, console locally. Every record
carries `service` and `version`. Event-path logs carry `txn_id` and `card_id` for
correlation. Nothing is logged per transaction on the hot path at INFO level; logging is
sampled or debug-only, because logging at 70k events/s *is* the bottleneck.

### Traces (Phase 5)
OpenTelemetry, with W3C `traceparent` propagated in Kafka headers, so one transaction can be
followed from simulator to scorer to sinks. Off by default locally (a Jaeger or Tempo
container doesn't fit the ADR-0003 budget), and sampled in CI load tests.

### Model and data observability (Phase 6)
Feature PSI and KS against frozen training bins, score distribution, decision rates, and
label-matured PR-AUC and recall, all exported as metrics, so model health sits on the same
dashboards and alerting path as system health.

### SLOs (initial, to be validated by measurement)
| SLI | Objective |
|---|---|
| Scoring latency, in-process, p99 | ≤ 5 ms |
| End-to-end freshness (event time to scored), p99 | ≤ 1 s at nominal load |
| Scored without degradation (not `degraded=true`) | ≥ 99.9% |
| Consumer lag on `txn.raw` | < 10 s sustained |
| T2 feature staleness | < 10 s |

Alert rules live in `infra/prometheus/` and burn-rate alerts are added in Phase 8.

## Consequences
Every performance claim in the docs must be reproducible from `benchmarks/`, and runtime
behaviour must be visible on the provisioned Grafana dashboards. A component without
metrics isn't done.
