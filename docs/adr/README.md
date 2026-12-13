# Architecture decision records

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | accepted |
| [0002](0002-python-version-and-dependencies.md) | Python 3.12, uv, optional heavy extras (smoke-tested) | accepted |
| [0003](0003-local-infrastructure.md) | Local infrastructure footprint (measured) and configuration | accepted |
| [0004](0004-event-contracts.md) | Event contracts: JSON + Pydantic, versioned, tolerant reader, integer cents | accepted |
| [0005](0005-simulator-and-external-validation.md) | Agent-based simulator, leakage controls, independent public-dataset validation | accepted |
| [0006](0006-replay-safety.md) | Replay-safe event and feature processing | accepted |
| [0007](0007-model-versioning-and-rollback.md) | Model versioning, promotion gates, rollback | accepted (design) |
| [0008](0008-observability.md) | Observability: metrics, logs, traces, SLOs | accepted |
| [0009](0009-feature-semantics-and-point-in-time-correctness.md) | Feature semantics, point-in-time correctness, reference engine as executable spec | accepted |
| [0010](0010-temporal-validation-and-label-maturity.md) | Temporal validation with label cutoff and maturity | accepted |
| [0011](0011-evaluation-methodology.md) | Evaluation metrics, operating points, card-cluster bootstrap | accepted |
| [0012](0012-probability-calibration.md) | Calibration chosen by temporal cross-fit | accepted |
| [0013](0013-public-dataset-validation.md) | Independent validation on public datasets (licensing, adapters) | accepted |
| [0014](0014-benchmark-taxonomy.md) | Benchmark taxonomy: component vs pipeline vs end-to-end | accepted |
| [0015](0015-model-promotion-policy.md) | Model promotion policy, fixed before any test set is opened | accepted |
| [0016](0016-online-feature-path.md) | Online feature path: Redis Lua T1, snapshot T2 aggregator, spec v2 (Spark deferred) | accepted |
| [0017](0017-scoring-worker-delivery-and-degradation.md) | Scoring worker: delivery semantics, micro-batching, degraded mode | accepted |
| [0018](0018-deep-models-ensemble-and-decision-rules.md) | Deep models, stacked ensemble and decision rules, pre-registered | accepted |
| [0019](0019-native-inference-engine.md) | Native inference engine (`rp_native`) and its parity contract | accepted |
| [0020](0020-promotion-policy-v3-latency-and-threshold-stability.md) | Promotion policy v3: single-transaction latency (G6) and threshold stability (G7) | accepted |
| [0021](0021-drift-detection-and-alerting.md) | Drift detection against a frozen reference profile; alerting policy | accepted |
| [0022](0022-feature-spec-v3-stationary-card-history.md) | Feature spec v3: no features that grow with observation time | accepted |
| [0023](0023-spark-batch-backfill.md) | Spark batch backfill, entity-partitioned, bit-identical to the reference | accepted |
| [0024](0024-fresh-holdout-evaluation-under-policy-v3.md) | Fresh-holdout evaluation under policy v3 (pre-registration and results) | accepted |
| [0025](0025-operator-observable-labels-and-label-maturity.md) | Operator-observable labels stay primary; label maturity and incomplete labels measured (OI-13) | accepted |
| [0026](0026-retraining-controller-and-automatic-rollback.md) | Retraining controller, bake guard and automatic rollback | accepted |
| [0027](0027-controlled-drift-experiment.md) | Controlled drift experiment for the retraining controller (pre-registration and results) | accepted |
| [0028](0028-promotion-policy-v4-proposal.md) | Promotion policy v4 and guard v2 (proposal, hashed before a counterfactual replay on burned data) | not adopted (ADR-0030) |
| [0029](0029-sagemaker-model-tier.md) | SageMaker model tier: BYOC contract, governance mapping, no deployment by default | accepted (local) |
| [0030](0030-policy-v4-independent-validation.md) | Independent validation of policy v4 and guard v2 on a fresh seed (pre-registration and results): not adopted | accepted |
| [0031](0031-dedupe-window-and-redis-capacity.md) | De-dup window becomes configurable (default 24 h kept); Redis sizing; capacity and degraded-mode alerts | accepted (local) |
| [0032](0032-immutable-decision-of-record.md) | Immutable decision of record: decision memo re-emitted on replay; append-only score log in Cassandra | accepted (local) |

New ADRs: copy [0000-template.md](0000-template.md).
