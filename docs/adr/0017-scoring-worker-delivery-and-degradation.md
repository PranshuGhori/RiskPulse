# ADR-0017: Scoring worker: delivery semantics, micro-batching and degraded mode

- **Status:** accepted (Phase 3)
- **Date:** 2026-12-11

## Context
The scoring worker turns `txn.raw` into decisions on `txn.scored`. It must never lose a
transaction, never double count card state, keep scoring when a dependency fails, and keep
per-card order. Phase 2 measured that scikit-learn's per-call overhead dominates single-row
scoring (HGB: 12.5 ms per row with OpenMP, about 0.8 ms with one thread).

## Decision

**Micro-batches.** Each batch is one `consume(≤500)` call, then:
1. Decode and validate with Pydantic. Invalid messages go to `txn.dlq` with the error,
   source topic and offset in headers, and the rest of the batch continues.
2. **One pipelined Redis round trip** for the whole batch: the watermark, one T1 `EVALSHA`
   per transaction in arrival order, and the T2 entity reads. Pipeline order keeps two
   transactions of the same card within one batch in order.
3. **One model call** for the batch, with inference pinned to one thread
   (`threadpoolctl` plus `n_jobs=1`). Scaling out means more processes, one per partition
   group.
4. Decide: DECLINE above the threshold fixed on validation for FPR 0.1 %, REVIEW above the
   one for 1 %, otherwise APPROVE.
5. Produce to `txn.scored` (key `txn_id`). The output carries the feature vector, the
   model version, the spec version, `t2_stale_ms` and `replayed`. The source's `sent_at_us`
   header is copied through for end-to-end latency.
6. **Flush, then commit synchronously.** Offsets are committed only after every output of
   the batch is acknowledged (`acks=all`, idempotent producer). Any undelivered output
   fails the batch *without* committing.

**Delivery semantics: at-least-once with idempotent effects** (ADR-0006). A crash
between step 2 and step 6 re-delivers the batch:
- T1 answers from the de-dup store, so card state is not touched again and the features
  are the first delivery's;
- T2 reads the same snapshot version, as long as it is still retained;
- `txn.scored` gets a second record with identical features and `replayed=true`.
  Consumers upsert by `txn_id`.

**Ordering.** `txn.raw` is keyed by card, so a card lives on one partition and one worker.
`cooperative-sticky` assignment avoids stop-the-world rebalances. Commits are synchronous per
batch, so a revoked partition has nothing in flight.

**Degraded mode.** A Redis error opens a circuit breaker. That batch and every batch during
the cooldown (5 s) are scored by the **degraded model**: T0 features only, chosen by the
ADR-0015 procedure among T0-only candidates (`hgb_t0`, validation recall at 0.1 % FPR 0.21
against 0.80 for the full model). These outputs carry `degraded=true` and the degraded
model's version. After the cooldown, one trial batch decides whether the breaker closes. T1
state is not updated for degraded transactions, so velocity features undercount for cards
active during the outage. This is a known limitation; a replay after the outage restores
state (ADR-0006 rebuild).

**Graceful shutdown.** SIGTERM finishes the current batch, flushes, commits and leaves the
group.

**Persistence writer** (`stream persist`). It consumes all three topics into Cassandra
with prepared, concurrent, idempotent upserts. Offsets are committed after the writes
succeed. On error it retries with exponential backoff (up to 10 s) and does not consume.
That is the backpressure: Kafka holds the data.

## Consequences
- **Tested against live Kafka and Redis:**
  - a forced failure after the Redis update and before the commit loses no transaction;
  - re-delivered transactions keep identical features;
  - every transaction's T0+T1 features equal the reference (no double counting);
  - an invalid message reaches the DLQ while the rest of the batch is scored;
  - with Redis unreachable, every transaction is scored degraded with no stall.
- **Latency is batching plus acknowledgements, not computation.** The flush-then-commit
  step waits for broker acks on every batch. That costs a few milliseconds per batch and
  buys "no output lost". Measured numbers are in docs/BENCHMARKS.md (end-to-end section).
- The model is loaded at start. Hot reload (`model.events`) is Phase 5.

## Alternatives considered
- *Kafka transactions (exactly-once):* cover Kafka→Kafka only. Redis would still need the
  de-dup store, so EOS adds latency (transaction commit) without completing the guarantee.
- *Asynchronous commits:* lower latency, but a crash can commit past outputs that were never
  acknowledged, which loses decisions.
- *Per-message processing:* simplest, but one Redis round trip and one model call per
  transaction caps a Python worker at a few hundred transactions per second (Phase 2
  single-row measurements).
