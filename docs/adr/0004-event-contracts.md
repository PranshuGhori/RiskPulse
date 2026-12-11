# ADR-0004: Event contracts (JSON + Pydantic, versioned, tolerant reader)

- **Status:** accepted
- **Date:** 2026-12-10

## Decision
- Events (`TransactionEvent`, `LabelEvent`, `ScoredTransaction`) are defined once, in
  `riskpulse/schemas/events.py`, and serialised as JSON with `orjson`.
- **Money is `amount_cents: int`.** Floats can't represent most decimal amounts exactly.
- **Timestamps are timezone-aware UTC** (RFC 3339 with milliseconds). Naive timestamps are
  rejected.
- **Evolution:** each event carries a `schema_version`. Adding an optional field is
  compatible. Removing or re-typing a field is breaking and bumps the version. Consumers
  ignore unknown fields (tolerant reader).
- **Producers trust their own output; consumers validate.** The simulator serialises
  straight from Arrow columns, skipping about 10 µs per event of Pydantic validation, and a
  contract test proves that the bytes parse as the schema. Consumers validate every message
  and send failures to `txn.dlq`.

## Alternatives considered
*Avro or Protobuf with a Schema Registry* gives broker-side compatibility checks and
smaller payloads, but costs another JVM container (about 0.5 GB, which ADR-0003's budget
can't spare) and adds tooling. The contracts live in one module, so migrating later is
mechanical.

## Consequences
JSON payloads are larger, which is acceptable: lz4 compression is applied, and 73k
events/s were measured. Compatibility is enforced by tests rather than by the broker.
