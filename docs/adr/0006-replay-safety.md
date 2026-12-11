# ADR-0006: Replay-safe event and feature processing

- **Status:** accepted (simulator and producer implemented in Phase 1; feature path specified here, implemented in Phase 3)
- **Date:** 2026-12-10

## Context
Kafka delivers at least once. Consumer crashes, rebalances, offset resets and deliberate
backfills all re-deliver events. A velocity counter that increments twice for one
transaction produces a *wrong feature*, a wrong score, and a skewed training set, all
silently. Replay safety therefore has to be designed in, not patched on.

## Invariants
1. **Stable identity.** Every event has a `txn_id` that never changes. Simulator ids are
   deterministic, so even a restarted producer re-sends the same ids.
2. **Event-time semantics.** Features depend on `event_ts`, never on wall-clock time, so
   processing an event later gives the same answer.
3. **Idempotent state transitions.** Applying the same event twice leaves state exactly as
   applying it once.
4. **Deterministic outputs on replay.** Re-processing an event returns the *same* features
   and score it produced the first time, not the current state.
5. **Idempotent sinks.** Every write is an upsert keyed by `txn_id`.

## Decision, layer by layer

| Layer | Mechanism | Status |
|---|---|---|
| Producer | Idempotent Kafka producer (`enable.idempotence`, `acks=all`), so broker retries create no duplicates. Restart with `--skip-events N` replays exactly the remaining stream (tested) | ✅ Phase 1 |
| Ordering | Key = `card_id`, so each card's events land in one partition, in order (tested end to end against Kafka) | ✅ Phase 1 |
| T1 online features (Redis) | A single Lua script runs atomically: `SET seen:{c:<card>}:<txn_id> NX` → if the transaction is new, update the bucketed counters and **store the computed feature vector under the de-dup key**; if it was already seen, **return the stored vector** without touching state. This satisfies invariants 3 and 4. The de-dup TTL (24 h) bounds the safe replay window | Phase 3 |
| Out-of-order events | Counters are bucketed by event time, so a late event lands in its own bucket. "Time since last transaction" uses `max(last_ts)`. Spark T2 uses watermarks with bounded allowed lateness | Phase 3 |
| T2 streaming aggregates (Spark) | Checkpointed Structured Streaming. `foreachBatch` writes each batch's Redis updates and `t2:_batch:<job> = batch_id` in one `MULTI` transaction, and skips any `batch_id` at or below the stored one | Phase 3 |
| Scoring output | `txn.scored` is keyed by `txn_id`. Cassandra `scores_by_txn` is an upsert. The scored event carries the feature vector, so a replay can be audited | Phase 3 |
| Persistence | Every Cassandra table's primary key contains `txn_id`, so writes are upserts. Offsets are committed only after the write succeeds | Phase 3 |

## Replays older than the de-dup window
Replaying more than 24 hours, for example after a bug fix or a feature change, is a
**rebuild**, not a replay:
1. Pause the scorers.
2. Delete the affected T1 keys, or bump the feature-spec version so a new key namespace is
   used.
3. Reset the consumer group to the start timestamp.
4. Replay.

This is a documented runbook procedure (Phase 8), and the chaos tests cover it.

## Alternatives considered
- *Kafka exactly-once transactions:* cover only Kafka-to-Kafka. Redis and Cassandra writes
  would still need idempotency, so EOS adds complexity without completing the guarantee.
- *In-process state with a changelog topic (the Kafka Streams pattern):* faster, but a
  rebalance means restoring state, which complicates failover (ARCHITECTURE §4).

## Verification
- Phase 1: resume-equivalence test, deterministic-dataset test, and per-card ordering test
  against a live broker.
- Phase 3 ✅ (`tests/integration/test_online_parity.py`, `test_stream_recovery.py`):
  - a Hypothesis property test feeds the Lua path an event sequence with arbitrary
    duplicates; every delivery returns its first delivery's features, and every
    transaction's features equal the reference's (0 mismatches over 8 patterns, 2,500
    transactions);
  - a crash test fails a scorer after its Redis writes and before its offset commit, then
    restarts it. Nothing is lost, re-delivered transactions keep identical features
    (`replayed=true`), and every T0+T1 feature equals the reference (nothing double counted);
  - the T2 aggregator restarted from a checkpoint re-publishes byte-identical versions.
