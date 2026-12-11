# ADR-0003: Local infrastructure footprint and configuration

- **Status:** accepted
- **Date:** 2026-12-10

## Context
Measured on the development machine (Apple M3, 8 GB RAM) on 2026-12-10:

| Observation | Value |
|---|---|
| Swap in use before starting anything | 6.2 GB of 7.0 GB (already heavy memory pressure) |
| Docker Desktop VM memory | 3.8 GiB |
| Other local containers already running | ~1.3 GB (an unrelated project; left untouched) |
| Host port 6379 | already taken by that project's Redis |

The original budget (~5.5 GB for the whole stack, ARCHITECTURE §12 v1) doesn't fit.

## Decision
1. **Profiles with hard memory limits.** `core` = Kafka (768 MB limit, 384 MB heap) + Redis
   (256 MB limit, `maxmemory 192mb`) + Cassandra (1.5 GB limit, 512 MB heap). Measured idle:
   Kafka 370 MB, Redis 18 MB, Cassandra 1.07 GB, **≈1.45 GB total**. Under a 300k-event
   produce burst, Kafka peaked at 600 MB, still within its limit.
   Cassandra's heap used only 106 MB at idle; the rest of its resident memory is JVM native
   memory and page cache. Its limit was raised from 1.2 GB to 1.5 GB after it reached
   1.14 GB of 1.17 GB.
2. **Host ports are configurable** (`RISKPULSE_REDIS_PORT`, etc., in the gitignored
   `infra/.env`). The defaults stay standard.
3. **Heavier verification runs in CI.** GitHub's hosted runners for public repositories
   have 16 GB of RAM, so the full integration suite runs there on every PR.
4. **Configuration choices:**
   - Kafka 4.4 in KRaft mode (ZooKeeper was removed in 4.x), with
     `auto.create.topics.enable=false`. Topics come only from `riskpulse infra bootstrap`,
     so a mistyped topic name fails instead of silently creating a topic.
   - Redis 8.2 with `maxmemory-policy noeviction`. An evicted velocity counter would
     silently produce wrong features, whereas a failed write trips the scorer's circuit
     breaker, which is visible. AOF `everysec` means at most about 1 s of state can be lost,
     and Kafka replay rebuilds it.
   - Cassandra 5.0 accessed through driver execution profiles (token-aware, DC-local
     routing). The legacy constructor parameters raise deprecation warnings, and the test
     suite treats warnings as errors.

## Alternatives considered
- *Stopping the other project's containers:* not ours to stop.
- *ScyllaDB instead of Cassandra:* CQL-compatible and fast, but its default memory
  reservation is larger and it isn't in the required stack.
- *Valkey instead of Redis:* fully open source (BSD). Redis 8 is used as specified, and the
  application talks to it only through the standard protocol, so swapping later is a
  one-line change.

## Consequences
The `core` stack fits next to other work on an 8 GB laptop. Spark (Phase 3) and
Prometheus/Grafana have to be started on demand, not alongside everything else.
