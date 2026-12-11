## What & why

<!-- One paragraph: the change and the reason for it. Link the plan phase or issue. -->

## How it was verified

- [ ] `make check` passes (lint, mypy --strict, unit tests, coverage ≥ 85%)
- [ ] `make test-integration` passes (if Kafka/Redis/Cassandra code changed)
- [ ] Benchmarks re-run and `docs/BENCHMARKS.md` updated (if a hot path changed)

## Design impact

- [ ] No change to event contracts, **or** the change is additive and `schema_version` rules are followed (ADR-0004)
- [ ] No change to feature semantics, **or** online/offline parity tests are updated
- [ ] Architectural decision recorded in `docs/adr/` (if one was made)
- [ ] `CHANGELOG.md` updated under *Unreleased*
