# ADR-0016: Online feature path: Redis Lua for T1, snapshot aggregation for T2

- **Status:** accepted (Phase 3)
- **Date:** 2026-12-11
- **Changes:** the feature spec to version 2 (T2 snapshot semantics); the T2 component
  named in ARCHITECTURE §2 (Spark Structured Streaming → a Python snapshot aggregator; see
  "Spark" below)

## Context
Phase 3 has to serve the 34 features of the spec online, and they must equal the offline
backfill's features (ADR-0009). Three things make that hard:

1. **T1 (card velocity) must be exact and replay-safe.** It is read and updated on every
   transaction, under at-least-once delivery (ADR-0006).
2. **T2 (cross-entity aggregates) is computed asynchronously.** Spec v1 defined it as "events
   with `ts <= t − 10 s`, windows anchored at `t − 10 s`", with millisecond resolution. An
   asynchronous aggregator publishes state *as of its own progress*, not as of each
   transaction's `t − 10 s`. So v1 could only ever be matched approximately online, and the
   size of the mismatch depends on aggregator timing.
3. **The development machine.** The Docker VM has 3.9 GB, shared with other projects. A Spark
   driver plus executor needs 1–1.5 GB on top of Kafka, Redis and Cassandra.

## Decision

### T1: one atomic Lua script per transaction
`online/t1.lua` de-duplicates on `txn_id`, returns the card's pre-transaction quantities
(`T1Snapshot`) and applies the transaction, all in one Redis call. The snapshot is stored
under the de-dup key, so a redelivery gets the same answer and changes nothing.

- **Bit-exact by construction.** Python computes every transcendental value (`log1p`, `sin`,
  `cos`) and passes it as the shortest exact decimal (`repr`). Lua only adds, subtracts,
  multiplies and divides, in the reference's order. IEEE-754 then makes the state identical.
  State is msgpack, which keeps doubles exact. Numbers come back as `%.17g`.
- **One implementation of the feature transforms.** The script returns *quantities*, not
  features. Online and offline both call `engine.t1_features(snapshot)`. Only the state
  transition exists twice, and the parity test checks it.
- Spec constants are substituted into the script when it is loaded, so the script's SHA
  depends on the spec. Keys are namespaced by spec version, and card keys carry the
  `{c:<card>}` hash tag (one slot, so it works on Redis Cluster).

### T2: snapshots on a fixed event-time grid (spec v2)
T2 is now read from **snapshot** `B(t) = floor((t − 5 s) / 5 s) · 5 s`. Snapshot `B` holds
every event and label with `ts < B`, with windows anchored at `B − 1`. Staleness is therefore
in (5 s, 10 s], still within the 10 s freshness SLO. Offline, this changes only the anchor
in `FeatureEngine` (`spec.t2_ref`).

The **aggregator** (`online/t2.py`, `online/aggregator.py`) reuses the reference's
`T2State`. Every T2 value depends on the *set* of events before the anchor, not on their
order (sums, per-card max timestamps), so applying events in arrival order reproduces the
reference exactly. It publishes per-entity **versions**: a new version only when the value
changes, either because an event touched the entity or because an expiry timer fires on the
first boundary where data leaves one of its windows. The reader takes the newest version at or
before `B(t)`. No version was written in between, so the value at `B(t)` is the same.

- **Watermark.** Every partition is time-ordered (the producer emits in event time). A
  partition with unread data bounds the watermark by its newest timestamp. A caught-up
  (idle) partition bounds it by `settled_newest − allowed_lateness` (2 s), where
  `settled_newest` is the newest timestamp seen on any partition at least **50 ms of wall
  time** ago. Idleness comes from the high watermark that the Kafka client caches with every
  fetch response, so it costs no broker call and is checked on every loop iteration. Readers
  fetch the watermark key *before* the entity keys, so a read is "exact" only if the snapshot
  it needed was fully published.
- **Why a wall-clock grace (found by the benchmarks).** A partition can look idle while its
  next record is still in the producer's linger buffer or in flight. That race lasts
  milliseconds of wall time, which in a time-compressed replay is many seconds of event
  time, beyond any event-time lateness allowance. The measured sequence:
  - first design (idleness from a broker query every 200 ms): 0 late events, but only 1–6 %
    exact reads at 2,000–5,000 transactions/s;
  - cached watermark without the grace: 70 % exact, but 7,146 late events at 2,000/s;
  - with the grace: see BENCHMARKS.

  In real time the grace costs 50 ms of a 5 s freshness budget. It holds at any replay
  speed, because the producer emits in event-time order.
- **Retention.** Versions older than the retention horizon (15 min of event time; 6 h in
  time-compressed benchmarks) are pruned. A reader further behind is flagged `overrun`.
- **Late events.** These are events older than the published watermark. They go into the
  next snapshot and are counted (`riskpulse_t2_late_events_total`). Published snapshots are
  never revised.
- **Recovery.** The aggregator state and the Kafka positions are checkpointed together
  (atomic replace). On restart, the Redis watermark is moved *back* to the checkpoint
  (conservative), and the stream is replayed from the checkpointed positions. Replayed
  boundaries produce byte-identical versions (tested), so re-writes are idempotent.
- **Freshness is part of every decision.** The scorer records `t2_stale_ms`: the event-time
  distance between the snapshot it needed and the newest published one. Exact, stale and
  overrun reads are counted.

### Spark
**Spark is not in the Phase 3 serving path. This is a deliberate deviation from the
original brief's stack.**
- *Semantics:* Structured Streaming's natural sink pattern (`foreachBatch` writing the
  latest aggregate per key) publishes "state as of the batch". Matching the reference
  exactly needs per-entity versioning and expiry timers. In Spark that means
  `transformWithState` with custom timers, which is a second, harder-to-test implementation
  of the same contract.
- *Resources:* it would not fit next to Kafka and Redis in the shared 3.9 GB Docker VM
  without starving other projects.
- *Correctness:* reusing `T2State` leaves only the plumbing (watermark, versions, Redis) to
  test.

Spark keeps its place in the design for **batch** work: retraining extracts from Cassandra
(Phase 6). A Structured Streaming implementation of the same snapshot contract can be added
under the `stream` compose profile. The parity tests here define its acceptance criteria.

## Consequences
- **Parity, measured:** on a 6-day simulated stream (about 19.5k transactions), all 34
  features from the online path equal the reference **bit for bit**. Under any pattern of
  redelivery (Hypothesis, 8 patterns), every transaction keeps its first delivery's features.
  Neither result needs a tolerance.
- The spec change re-ran the Phase 2 baselines (v2 results in `reports/phase3/simulator`).
  The ranking is unchanged (HGB test PR-AUC 0.646 against 0.648 under v1).
- **Time-compressed replays make T2 stale in event time.** A 5,000 transactions/s replay
  of this simulator runs about 5,000× faster than real time, so 36 ms of aggregator lag is 3
  minutes of event time. Benchmarks report the share of exact reads together with the
  compression factor. At real-time rates the same wall-clock lag is far inside the 5 s budget.
- **Limits:** one aggregator instance (sharding by entity is Phase 7). The watermark is one
  key per namespace (a Redis Cluster deployment needs one per shard). The T1 state per card
  is about 1 KB, and the de-dup key about 300 B per transaction for 24 h.

## Alternatives considered
- *Keep v1 semantics and accept approximate parity:* this would make the parity test a
  tolerance test that hides real bugs.
- *Two Redis round trips for T1 (read state, compute in Python, compare-and-set):* this
  would reuse the reference code verbatim. It doubles the round trips, and it needs fencing
  during rebalances.
- *Flink:* stateful per-event features with timers are its strength, but it isn't in the
  required stack and is heavier still.
