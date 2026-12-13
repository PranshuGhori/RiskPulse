# ADR-0031: De-dup window and Redis capacity

- **Status:** accepted (local)
- **Date:** 2026-12-12
- **Relates to:** ADR-0006 (replay safety), ADR-0017 (degraded mode), ADR-0021 (alerting)

## Context

**Already known.** The sizing was already known:
- Phase 3 recorded about 300 B per transaction for 24 h, and about 500k transactions of
  de-dup state in the 192 MB development cap (PLAN, Phase 3 findings).
- ARCHITECTURE §7 chose `noeviction`: a full Redis fails writes, the breaker opens, and
  scoring degrades instead of silently dropping state.

**What Phase 8 adds:**
- nothing alerted on it;
- leftover keys make it happen in practice;
- the window could not be changed without a code edit.

T1 is exactly-once per transaction because the Lua script stores a "seen" snapshot per
transaction (ADR-0006). A redelivered transaction is then answered from the snapshot instead
of being counted twice. The snapshot's TTL is the **replay window**, and it was fixed at
24 h of wall-clock time.

### Measured (Phase 8, local Redis 7, 9,143 simulator transactions)

| item | size |
|---|---|
| seen key, `MEMORY USAGE` mean | 297 B |
| card-state key, mean | 413 B, one per active card |
| `used_memory` growth, all in | **433 B per transaction** |
| seen key PTTL | 86,399,012 ms (24 h) |

So de-dup memory is about `rate × window × 300 B`, plus card state:

| sustained rate | de-dup memory (24 h window) |
|---|---|
| 5 tx/s | 130 MB |
| 100 tx/s | 2.6 GB |
| 5,000 tx/s (the Phase 3 target) | **130 GB** |

The local Redis is configured with `maxmemory 192mb` and `noeviction`. Earlier stream
benchmarks reached 157 MB after 300k transactions, and nothing ever expired within a run.

**Failure mode, demonstrated.** With `maxmemory` set 1 MB above current use:
- 21 batches succeeded, then every T1 `EVALSHA` failed with `OutOfMemoryError`;
- the worker treats it as a Redis failure: the circuit breaker opens and **all** traffic is
  scored by the T0-only degraded model (ADR-0017).

Nothing alerted on this. The only symptom was a recall drop.

**The same failure in the full pipeline (stream benchmark, 2 scorers).**
- **Start:** Redis held 135 MB from earlier runs: de-dup snapshots, plus card state and T2
  versions of the *retired* feature spec v2.
- **Run:** a 120k-event run at 5,000/s filled it to 191.9 MB within about 15 s.
- **Result:** **55,882** transactions were then scored by the degraded model, and the run
  still "completed", with 0 lost.
- **Evidence:** kept as
  `benchmarks/results/phase8-5k-2scorer-INVALID-redis-saturated-20261212T171224Z.json`.
- **Full-pipeline cost:** on a dedicated Redis, the same benchmark used 155–157 MB for
  300k transactions, including T2 versions. That is about **0.53 KB per transaction**.

**A spec migration leaves the old namespace behind.**
- Keys are namespaced by feature spec. After spec v2 was retired, 400k keys stayed under
  `rp:2-35179eb398`:
  - de-dup snapshots, until their 24 h TTL;
  - card state, up to 30 days;
  - T2 entities, up to 35 days.
- Nothing reads them, and nothing removes them.

## Decision

1. **The window becomes a setting,** `redis.dedupe_window_s`, environment
   `RISKPULSE_REDIS__DEDUPE_WINDOW_S`. **The default stays 86,400 s**, so ADR-0006's
   guarantee is unchanged unless a deployment chooses otherwise.
   - A shorter window is safe only when redelivery is bounded: Kafka redelivers
     uncommitted offsets after a consumer restart or rebalance, which is minutes, not a
     day.
   - A redelivery older than the window is counted again (over-count). This is the
     trade-off, and it is the operator's to make.
2. **Size Redis for it:** `maxmemory ≥ 1.5 × (rate × window × 300 B + cards × 413 B)`.
3. **Alert before it happens** (`infra/prometheus/rules/capacity.yml`, promtool-tested):
   - `RiskPulseRedisMemoryHigh`: > 80 % of maxmemory for 5 min, ticket;
   - `RiskPulseRedisMemoryCritical`: > 95 % for 1 min, page;
   - `RiskPulseScoringDegraded`: > 1 % of transactions scored by the degraded model for
     5 min, page.

## Rejected

| option | why rejected |
|---|---|
| `volatile-ttl` / `allkeys-lru` eviction | Silently drops card state or de-dup keys, so features become wrong (under- or over-count) with no error. `noeviction` fails loudly instead. |
| Storing a hash of the feature vector instead of the snapshot | Saves bytes but cannot answer a redelivery with the original features, so the replay guarantee is lost. |
| Lowering the default | That would weaken ADR-0006 without the owner deciding it. |

## Consequences

- The local stack, at the 192 MB default and the 24 h window, sustains about **5 tx/s
  over a day**, or about **450k transactions** in a burst.
  - Benchmarks and soaks longer than that must raise `maxmemory` or shorten the window,
    and must say which.
  - Recorded in `docs/LIMITATIONS.md`.
- The production sizing above is a calculation from one local measurement, not a tested
  deployment.
- **After a spec migration:** delete the old namespace's keys, or size for both until they
  expire:
  `redis-cli --scan --pattern 'rp:<old-spec>*' | xargs redis-cli DEL`.
  - Not automated (LIMITATIONS).
  - The local stack still holds spec v2's keys: they are cache data, left for the owner to
    remove.

## Update (2026-12-12, final stabilization)

- **Decision memos (ADR-0032).** Each scored transaction also gets a memo key in the same
  window: `MEMORY USAGE` 208 B (92 B value). This changes the sizing:
  - **T1 path:** about 300 B → **about 510 B per transaction** (seen key + memo);
  - **full pipeline:** about 0.53 KB → **about 0.74 KB**;
  - **formula:** `maxmemory ≥ 1.5 × (rate × window × 510 B + cards × 413 B)`;
  - **5,000 tx/s over 24 h:** about **220 GB**, not 130 GB.

  Not re-measured end to end with a stream benchmark: the 208 B is per key.
- **Retiring a namespace** is now a command instead of the `redis-cli … | xargs DEL` line
  above:
  - `riskpulse infra redis-namespaces` lists each namespace with its key kinds, the age of
    its newest write and an estimated size;
  - `riskpulse infra purge-namespace <ns> [--execute]` is a dry run by default. It refuses
    the serving namespace, and any namespace written or read within `--min-idle-s`
    (default 1 h).
- **The local spec-v2 namespace was removed** after these checks: 400,342 keys, and Redis
  `used_memory` went from 148.7 MB to 1.3 MB. The record is
  `reports/final/redis-purge-spec-v2.json`.
