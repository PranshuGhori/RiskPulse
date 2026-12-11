# ADR-0001: Record architecture decisions

- **Status:** accepted
- **Date:** 2026-12-10

## Context
RiskPulse makes many trade-offs (latency against freshness, exactness against memory,
managed against self-hosted) that are hard to reverse-engineer from code alone.

## Decision
Significant decisions are recorded as short ADRs in `docs/adr/`, numbered sequentially and
never deleted (they get superseded instead). `docs/ARCHITECTURE.md` describes the *current*
design and links to the ADRs that justify it.

## Consequences
Reviewers can challenge a decision against its recorded context. New evidence, such as a
benchmark result, is a reason to supersede an ADR, not to edit history.
