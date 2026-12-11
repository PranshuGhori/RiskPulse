# Benchmarks

Every number here is reproducible with a command, and the raw result is committed in
`benchmarks/results/`. Numbers are added phase by phase. The engineering targets they
track are in [ARCHITECTURE §11](ARCHITECTURE.md#11-engineering-targets).

## Test environment

| | |
|---|---|
| Machine | Apple M3 (8 cores), 8 GB RAM, macOS 26.6 |
| Containers | Docker Desktop 29.8 VM with 3.8 GiB. Kafka 4.4 single broker (KRaft, 384 MB heap) |
| Python | 3.12.13, confluent-kafka 2.16.2 (librdkafka 2.16.0) |
| **Caveat** | The host was under **heavy memory pressure**: 7.9 of 9.2 GB swap in use, 17–19% of memory free, with other unrelated containers running. Run-to-run variance is high (for example, unpaced Kafka throughput measured 49k–73k events/s across runs). Treat these numbers as conservative lower bounds; a quiet machine will do better. |

## Phase 1: simulator

Command: `make bench` (`benchmarks/bench_simulator.py`). Raw result:
[`simulator-20261211T052653Z.json`](../benchmarks/results/simulator-20261211T052653Z.json).

### Batch generation

| Measurement | Result |
|---|---|
| In-memory generation and Arrow formatting (20k customers × 14 days, 447k transactions, 3 repeats) | **294k transactions/s** median (233k min) |
| End to end to Parquet: `default.yaml`, 4.47M transactions, zstd, with a manifest | **21.0 s** (≈213k transactions/s), **224 MB** peak RSS |

The day-at-a-time columnar design keeps memory flat: peak RSS is set by the size of one
day, not by the length of the simulation.

### Kafka production (`txn.raw` + `txn.labels`, 12 partitions, `acks=all`, idempotent, lz4, `linger.ms=5`)

Ack latency is measured from `produce()` to the broker's acknowledgement
(`Message.latency()`), excluding the first second (connection setup and idempotent
producer initialisation).

| Mode | Throughput | Ack p50 | Ack p95 | Ack p99 | Failed |
|---|---|---|---|---|---|
| Unpaced, no prefetch | **59,223 events/s** | 466 ms | 879 ms | 986 ms | 0 / 300,000 |
| Unpaced, prefetch | 49,414 events/s | 28 ms | 600 ms | 755 ms | 0 / 300,000 |
| Paced 10k/s, no prefetch | 8,951 events/s | 6.5 ms | 31.6 ms | 41.8 ms | 0 / 100,000 |
| Paced 10k/s, prefetch (default) | **9,499 events/s** | **6.4 ms** | **15.2 ms** | **38.6 ms** | 0 / 100,000 |

**How to read this:**
- *Unpaced* measures maximum throughput. Its latency is **queueing**: the generator fills the
  producer's local buffer faster than one broker acknowledges, so latency ≈ queue depth ÷
  throughput. It is not broker latency.
- *Paced* measures latency at a sustainable load. The p50 of about 6.4 ms is dominated by the
  deliberate 5 ms `linger.ms` batching window.
- **Prefetch** (generating on a background thread) was added after the first paced run
  reached only 8.2k/s with p50 547 ms. The cause was a stall at every day boundary while
  about 80k events were generated, followed by the pacer bursting to catch up. Prefetch
  halves paced p95 and gets closer to the target rate, but costs about 17% of peak
  throughput, because two Python threads compete for the interpreter lock. It is the
  default; `--no-prefetch` is available for maximum-throughput runs.
- The first prefetch version buffered whole days and made things *worse* on this
  memory-starved host (it swapped). Chunking prefetch to 5,000 events, so at most about
  20k events are buffered, fixed that.
- Phase 1 target: ≥ 5,000 events/s. Met by about 10× (unpaced) and sustained with margin
  (paced).

### Container memory (`core` profile)

| | Idle | During the 300k-event burst |
|---|---|---|
| Kafka | 370 MB | 600 MB (limit 768 MB) |
| Cassandra | 1.07 GB | 1.14 GB (limit 1.5 GB) |
| Redis | 18 MB | 62 MB (limit 256 MB) |
