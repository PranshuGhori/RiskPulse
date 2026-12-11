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

New ADRs: copy [0000-template.md](0000-template.md).
