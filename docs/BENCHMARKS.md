# Benchmarks

Every number here is reproducible with a command, and the raw result is committed in
`benchmarks/results/` or `reports/`. Numbers are added phase by phase. The engineering
targets they track are in [ARCHITECTURE §11](ARCHITECTURE.md#11-engineering-targets).

**Every number has a kind** ([ADR-0014](adr/0014-benchmark-taxonomy.md)):

| Kind | Meaning | Measured so far |
|---|---|---|
| **Component** | one function in process, no I/O | simulator generation, feature engine, model inference |
| **Pipeline** | wall time of an offline batch job | dataset generation, feature backfill, experiment |
| **End-to-end** | an event through deployed services | Kafka production (producer → broker ack) only. **The scoring path has not been measured end to end yet (Phase 3).** |

A component number is never a claim about system latency.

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

## Phase 2: features and models

### Feature engine (component)

Command: `uv run python benchmarks/bench_features.py --dataset data/sim/default --days 14 --repeats 3`.
Raw result: [`features-20261211T150736Z.json`](../benchmarks/results/features-20261211T150736Z.json).
The reference engine is pure Python and single-threaded. The replay covers the first 14 days of
`default` (1,117,582 transactions plus labels). Latency is one `on_transaction` call:
the T2 queue advance, T0/T1/T2 computation and the state update.

| Mode | Throughput | p50 | p95 | p99 | p99.9 |
|---|---|---|---|---|---|
| Dedupe store on (online semantics) | 33.6k events/s | 18.9 µs | 40.3 µs | 92.5 µs | 551 µs |
| Dedupe store off (backfill) | 37.8k events/s | 18.2 µs | 29.3 µs | 57.5 µs | 328 µs |

Best of 3 repeats (by p50). **Across repeats, throughput varied 15k–38k events/s and p99
58–362 µs**, and the maximum single call reached 1.5–2.1 s. The p50 is stable. The tail
is this host: the process held about 1.3 GB (the replay list plus state for about
60k cards) on a machine with 6.8 of 8 GB swap in use, so page faults and full
garbage-collection passes over about 1M live objects land on individual calls.
Implications:
- the median cost of the Python specification is about 19 µs, which sets the baseline the
  C++ engine (Phase 5, target p99 ≤ 50 µs including inference) must beat;
- the online scorer must not hold large object graphs in the GC-tracked heap (`gc.freeze()`
  after warm-up, bounded state). Phase 3 measures this on the real path.

### Model inference (component)

Command: `uv run python benchmarks/bench_models.py --features data/features/default`.
Raw result: [`models-20261211T163933Z.json`](../benchmarks/results/models-20261211T163933Z.json).
Each model is refit on the default training window and given the calibrator chosen on validation,
then scored in process through `Scorer.predict_proba`. Feature computation, the network and
serialisation are excluded. Single-row timings are 3,000 consecutive calls on test rows.

| Model | Single row p50 | p99 | p99.9 | Batch 1,024 rows/s | Batch 65,536 rows/s |
|---|---|---|---|---|---|
| rules | 40 µs | 41 µs | 46 µs | 16.0 M | 9.0 M |
| logreg | 369 µs | 441 µs | 953 µs | 1.90 M | 3.72 M |
| random_forest (1 thread) | 3.64 ms | 4.14 ms | 5.15 ms | 74 k | 86 k |
| hgb (OpenMP, 8 threads) | 12.5 ms | 39.9 ms | 146 ms | 65 k | 212 k |

How to read this:
- **Single-row and batch costs measure different things.** HGB scores 212k rows/s in large
  batches, but a single row takes 12.5 ms. scikit-learn's per-call overhead (input validation,
  and for HGB the start of an OpenMP parallel region) is far larger than the model arithmetic.
- **The HGB single-row cost comes from thread dispatch, not from the trees.** A separate check
  used a synthetic model (50k × 34 rows, 300 iterations, `threadpoolctl.threadpool_limits(1)`).
  Single-row p50 fell from 11.8 ms with default threads to 0.82 ms with one thread, and p99 from
  24.4 ms to 0.95 ms. The online scorer must therefore pin inference to one thread per worker
  and scale with processes. Phase 3 measures this on the real path. Phase 5 replaces this path
  with a compiled tree evaluator.
- logreg's maximum (282 ms) is a single stall on a swapping host; its p99.9 is under 1 ms.
- None of these numbers is an end-to-end scoring latency. The online budget (ADR-0014) also
  includes feature computation (about 19 µs p50, above), Redis or state access, Kafka and
  serialisation.

### Feature backfill (pipeline)

`make features` on `default` (4,465,717 transactions, 56 days): **243 s** wall, of which 232 s
is the engine (about 52 µs/event on average). Peak RSS is **1.32 GB**. The per-event average is
higher than the 14-day component figure because engine state grows over 8 weeks and the host was
swapping (41 s of system time). A per-card prune of the 1-hour merchant list, added afterwards,
reduces state without changing any feature value. Source: the features manifest.

### Experiment (pipeline)

`make baselines`: **179 s** wall for 9 models plus 3 HGB grid points, calibration, 200-replicate
card bootstrap per model and both ablations (198 s on the first run; peak RSS 1.15 GB). Per-model fit and batch scoring
costs are in the report's *Cost* table ([REPORT.md](../reports/phase2/simulator/REPORT.md)).
External ULB run: 80 s, 590 MB peak RSS.
