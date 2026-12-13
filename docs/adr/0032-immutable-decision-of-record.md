# ADR-0032: Immutable decision of record: decision memo and append-only score log

- **Status:** accepted (local)
- **Date:** 2026-12-12
- **Resolves:** OI-22. **Amends:** ADR-0006 (invariant 4 and its Phase 8 amendment).
- **Relates to:** ADR-0016 (T2 point-in-time store), ADR-0026 (bake guard), ADR-0031
  (Redis capacity)

## Context

The Phase 8 chaos suite found that a redelivered transaction can get a **different score**
from its first delivery (ADR-0006 amendment):

- **Exact on replay:** T0 and T1. The T1 Lua script returns the snapshot stored at first
  delivery.
- **Re-read on replay:** T2, from the point-in-time version store. The model can also
  change between the two deliveries: a promotion or rollback moves the registry pointer
  and scorers follow it within seconds (ADR-0026).
- **Observed:** across 39 redeliveries no decision changed, but nothing guaranteed it.

Three places acted on this:

| consumer | behaviour before this ADR | effect of a differing replay |
|---|---|---|
| any `txn.scored` consumer | documented rule: keep the first record per `txn_id` | must implement the rule itself |
| Cassandra `scores_by_txn` | plain upsert by `txn_id` | keeps the **last** record: the audit trail can show a decision that was never the decision of record |
| bake guard (ADR-0026) | counted every record of the baking champion | a redelivered row was counted twice |

The owner asked for this to be fixed ahead of performance: "prioritize immutable
first-decision records, replay-safe scoring, and audit correctness".

## Decision

### 1. The scorer remembers each decision before producing it (decision memo)

After scoring a batch, and before producing its records, the scorer writes one memo per
freshly scored transaction:

- **Key:** `rp:<spec>:dec:{c:<card>}:<txn_id>`. Same hash slot as the de-dup key, so the
  layout still works on Redis Cluster.
- **TTL:** the de-dup window (`redis.dedupe_window_s`, ADR-0031).
- **Write:** `SET … NX`, so the first memo always wins.
- **Content (92 bytes,** `riskpulse/online/memo.py`**):**
  - score (float64), decision, model version, `scored_at`, latency, T2 staleness;
  - the six T2 features as the float32s the model saw.

  T0 and T1 are not stored: they are already bit-identical on replay.

On a redelivery the T1 script returns the memo alongside the stored snapshot, **in the same
round trip**. The scorer then re-emits the first record: same score, decision, model
version, `scored_at` and full feature vector. Only `replayed: true` differs. The current
model's output for that row is discarded.

**Crash windows:**

| the worker dies… | on redelivery |
|---|---|
| after the T1 call, before the memo write | nothing was produced; the transaction is re-scored and that becomes its first record |
| after the memo write, before or after producing | the memo is re-emitted: identical record |
| after a failed memo write (Redis error) | the record was still produced and is the first on the log, but a redelivery is re-scored. Counted in `riskpulse_scorer_errors_total{component="redis_memo"}`, and the breaker opens |

`riskpulse_scorer_replays_total{decision_source="memo"|"rescored"}` shows which path each
redelivery took.

### 2. Cassandra keeps every record, in log order (`score_log_by_txn`)

Migration `0003_score_log.cql` adds:

- **Primary key:** `PRIMARY KEY (txn_id, log_partition, log_offset)`, the record's
  position on `txn.scored`.
  - `txn.scored` is keyed by `txn_id`, so all records of a transaction share a partition
    and offset order is log order.
  - Persisting the same Kafka record again writes identical values, so the writer stays
    idempotent.
  - A different record (a replay) gets its own row.
- **Columns:** the score is stored as `double` (exact), and `replayed` and `t2_stale_ms`
  are kept.
- **Decision of record:** the first row,
  `SELECT … FROM score_log_by_txn WHERE txn_id = ? LIMIT 1`
  (`riskpulse.online.persist.decision_of_record`).

`scores_by_txn` is no longer written. Its rows are kept, because migrations never drop data.

### 3. The bake guard skips `replayed` records

The first delivery was already counted.

## Alternatives considered

| option | why not |
|---|---|
| Store only T2 in the T1 snapshot (the amendment's option a) | It needs T2 read *before* the Lua call: a second round trip on the read path. It also does not cover a model change between deliveries. The memo is written after scoring and read in the existing round trip |
| Store the whole emitted record | About 1 KB per transaction against 92 B. T0 and T1 are recomputable exactly |
| Lightweight transactions (`INSERT … IF NOT EXISTS`) on `scores_by_txn` | Paxos on every score write. Only safe if *every* writer uses LWT. It records only the first decision and drops the evidence that a replay happened |
| Inverted write timestamps (`USING TIMESTAMP` from the offset) | Obscure. It breaks deletes and TTL reasoning for the row |
| Leave it as a documented consumer rule | That was the Phase 8 state; the owner asked for it fixed |

## Consequences

- **Replay-safe scoring:** within the de-dup window, a redelivery emits the same decision,
  whatever happened to T2 or the champion in between.
  - Verified by unit tests (model swapped between deliveries), the integration crash test
    (records equal in every field but `replayed`) and the chaos suite (`make chaos`;
    `reports/final/chaos.json`).
- **Audit:** the first decision is never overwritten in Cassandra, and every redelivery is
  visible as a later row.
- **Memory:** +208 B per transaction in Redis (`MEMORY USAGE` of a memo key). The full
  pipeline goes from about 0.53 KB to **about 0.74 KB per transaction** (ADR-0031,
  update).
- **Latency:** one more pipelined Redis round trip per micro-batch (up to 500 `SET`s),
  timed as `riskpulse_scorer_stage_seconds{stage="memo"}`. Its cost is measured in
  `docs/BENCHMARKS.md` (final stabilization).
- **What still re-scores:**
  - a redelivery after the de-dup window expired;
  - a transaction first scored in **degraded mode**: no Redis, so no snapshot and no memo
    (ADR-0017);
  - Redis data loss: no `appendfsync always`; AOF fsyncs every second.

  In each case the score log still keeps the first record as the decision of record.
- **Clock:** "first" means first on the log, not earliest `scored_at`. Recreating the
  `txn.scored` topic resets offsets: the score log assumes the topic's identity, like every
  Kafka offset.
