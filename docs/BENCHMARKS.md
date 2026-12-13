# Benchmarks

Every number here is reproducible with a command, and the raw result is committed in
`benchmarks/results/` or `reports/`. Numbers are added phase by phase. The engineering
targets they track are in [ARCHITECTURE §11](ARCHITECTURE.md#11-engineering-targets).

**Every number has a kind** ([ADR-0014](adr/0014-benchmark-taxonomy.md)):

| Kind | Meaning | Measured so far |
|---|---|---|
| **Component** | one function in process, no I/O | simulator generation, feature engine, model inference |
| **Pipeline** | a multi-stage path in one process, or an offline batch job | dataset generation, feature backfill, experiment; in-process scoring including the Redis round trip (Phase 3) |
| **End-to-end** | an event through deployed services | Kafka production (producer → broker ack); the scoring path, producer → `txn.raw` → T2 + scorer → `txn.scored` → consumer (Phase 3) |

A component number is never a claim about system latency.

## Summary (as of the final stabilization, 2026-12-12)

The headline numbers, each with its kind and its status against the
[ARCHITECTURE §11](ARCHITECTURE.md#11-engineering-targets) target. Details and raw results
are in the phase sections below. Targets that are not verified are listed in
[LIMITATIONS §7](LIMITATIONS.md#7-performance-targets-not-verified).

| What | Kind | Result | Target | Status |
|---|---|---|---|---|
| Dataset generation, 4.47M transactions | pipeline | 21 s, 224 MB peak RSS | none | measured |
| Kafka production, `acks=all` | end-to-end | 59k events/s max; at 10k/s, ack p99 39 ms | none | measured |
| Model inference, one transaction, `rp_native` | component | p99 **13.6 µs** (Phase 5 ensemble) | p99 ≤ 50 µs | ✅ |
| In-process scoring incl. Redis and the decision memo, 1 transaction | pipeline | p50 **0.40 ms**, p99 **0.99 ms** (v3 HGB champion, native, median of 3 runs; final) | p50 ≤ 1 ms, p99 ≤ 5 ms | ✅ |
| Streaming, 5,000/s, 2 scorers | end-to-end | 4,808–4,991 tx/s; e2e p99 0.8–5.8 s over 3 runs; 0 lost (Phase 8, **before** the decision memo) | ≥ 5,000/s, lag bounded | ⚠️ not established (OI-1) |
| `POST /v1/score` | end-to-end | not built | p99 ≤ 15 ms at 500 rps | ❌ not built (OI-8) |
| Faults: scorer, T2, broker, Redis mid-stream | end-to-end | 0 lost, 0 double counted; 33 of 33 redeliveries identical to the first record (final) | 0 lost; replays idempotent | ✅ locally, one host |
| Spark backfill vs reference, 6.1M rows | pipeline | bit-identical; 357 s vs 228 s (slower on one machine) | parity | ✅ parity, ⚠️ no speedup (OI-14) |
| Model container `/invocations`, batch 1, loopback | end-to-end | p99 0.79–1.47 ms (Phase 7, not on AWS) | none | measured |
| T2 aggregator, backlog replay | pipeline | ≥ 481 MB peak RSS on a mixed backlog | under the 768 MB limit | ⚠️ partial (OI-9) |
| Redis per transaction, de-dup window | pipeline | about 0.74 KB (0.53 KB measured in Phase 8 + 208 B decision memo per key) | sized per ADR-0031 | measured; production sizing is a calculation |

## Commit references

Before the repository was first pushed (2026-12-12), the history was rewritten once to
remove co-author trailers from the commit messages. File contents, authors and dates are
unchanged, but every commit hash changed.

Results files (`git_sha`), the evaluation ledger and the prose in these docs keep the hash
recorded at the time. They are records, so they are not edited. This table maps those
recorded hashes to the published ones.

| recorded | published |
|---|---|
| `1fe2415` | `fdf45e5` |
| `8396593` | `79c25d1` |
| `251de4f` | `d761b91` |
| `209344a` | `2a67ad2` |
| `5f1aca4` | `6d40cac` |
| `95dc098` | `efda8a4` |
| `3f93498` | `af22278` |
| `c3d93d2` | `68d67b3` |
| `b623222` | `7a7c89a` |
| `7af0379` | `d35f170` |
| `028110b` | `7e5a231` |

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

## Phase 3: streaming path

All runs use the v2 champion (**logistic regression**, chosen under ADR-0015) and the code of the
Phase 3 working tree on top of commit `7af0379`. They ran on the same machine and under the same
memory pressure as above (7.0–7.4 of 8 GB swap in use). Kafka, Redis, the producer, the T2
aggregator, the scorer(s) and the measuring consumer all share the 8 cores. Every run
namespaces its Redis keys and deletes them afterwards.

### In-process scoring including the Redis round trip (pipeline)

`make bench-scoring` (`benchmarks/bench_scoring.py`). The path is: decoded transactions → one
pipelined Redis round trip (T1 Lua script for each transaction, plus the T2 snapshot reads) →
feature assembly → champion model on one thread. Card state is warmed by replaying 2 days
(151,703 transactions); the timed calls use the following day. Raw result:
[`scoring-20261211T181012Z.json`](../benchmarks/results/scoring-20261211T181012Z.json).

| Batch | Calls | Per call p50 / p99 | Of which Redis + features (p50) | Model (p50) | Mean per transaction | Throughput, one thread |
|---|---|---|---|---|---|---|
| 1 | 2,000 | **0.95 ms / 3.47 ms** | 0.42 ms | 0.46 ms | 1,141 µs | 877/s |
| 32 | 2,000 | 5.24 ms / 7.32 ms | 4.68 ms | 0.56 ms | 171 µs | 5,844/s |
| 256 | 54 | 27.3 ms / 34.0 ms | 26.4 ms | 0.89 ms | 108 µs | 9,236/s |

- **ARCHITECTURE §11 target** (p50 ≤ 1 ms, p99 ≤ 5 ms for one transaction): **met**, with
  little p50 margin.
- At batch sizes above 1 the cost is the T1 script: about 100 µs per transaction for the Lua
  call, the msgpack decode and re-encode of the card state, and parsing the reply in Python.
  The model's per-call overhead is amortised. This per-transaction cost sets the capacity of
  one scorer process (about 6–9k transactions/s before decode, produce and commit).

### End to end: producer → Kafka → T2 aggregator + scorer → Kafka → consumer

`make bench-stream` (`benchmarks/bench_stream.py`). How it runs:
- It starts the T2 aggregator and N scorer processes on fresh consumer groups and a fresh Redis
  namespace, then the simulator producer at a fixed rate or speed-up (default population).
- A separate consumer reads `txn.scored`.
- **Latency** runs from the producer's wall clock (`sent_at_us` header, stamped at `produce()`)
  to the consumer's arrival time. The first 5–10 s are excluded as warm-up.
- **"To scorer produce"** ends at the scorer's own `produce()` (record CreateTime), which
  excludes the output hop.

| Run | Offered | Scored / s | Lost | E2E p50 / p95 / p99 / max | To scorer produce p50 / p99 | Worker batch p50 / p99 | Peak RSS (scorer, T2) |
|---|---|---|---|---|---|---|---|
| 1 scorer, 2,000/s, 150k events | 2,000/s | 2,008 | **0** | **19.0 / 37.3 / 62.8** / 203 ms | 15.4 / 56.2 ms | 3.8 / 30.4 ms | 182, 328 MB |
| 1 scorer, 5,000/s, 300k events | 5,000/s | 4,983 | **0** | 50.8 / 693 / 1,037 / 1,147 ms | 45.4 / 1,030 ms | 19.7 / 180 ms | 199, 320 MB |
| 2 scorers, 5,000/s, 300k events | 5,000/s | 5,029 | **0** | 35.1 / 472 / 842 / 1,020 ms | 29.8 / 827 ms | 10.9 / 284 ms | 196 + 199, 394 MB |
| 1 scorer, speed-up 300 (20k events) | 163/s | 163 | **0** | 19.3 / 28.1 / 38.7 / 80 ms | 15.8 / 33.0 ms | 3.5 / 7.3 ms | 190, 102 MB |

Raw results: `benchmarks/results/stream-*-20261211T17*.json` and `…T18*.json`.

What the numbers say:
- **Throughput target** (≥ 5,000 transactions/s sustained with bounded lag) is **met**: all
  300k transactions were scored, none lost, and the backlog never exceeded about 1.2 s.
- **The 5,000/s tails are queueing, not computation.** One scorer runs at roughly 60–85 % of
  its measured capacity at that rate, on a machine where every other process competes for the
  same cores and memory is swapping. A second scorer halves the median but leaves tails of
  hundreds of milliseconds. At 2,000/s the p99 is 63 ms.
- **Latency floor.** About 15 ms of the 19 ms median at low load happens before the scorer's
  `produce()`:
  - the simulator's 5 ms producer linger;
  - the broker append;
  - the scorer's 5 ms fetch wait and poll;
  - the batch itself (median 3.5–4 ms);
  - the `acks=all` flush before the offset commit (ADR-0017).

  Each of these is a configuration trade-off, not a cost of the feature path.
- **Nothing was lost, degraded or replayed** in any run.

### T2 freshness under time compression

T2 features read the 5 s snapshot grid (ADR-0016). A read is *exact* when its snapshot was
fully published at read time. The aggregator's wall-clock lag is the 50 ms idle grace plus the
2 s event-time lateness allowance, plus processing. A replay at compression *c* turns 50 ms of
wall time into 50 ms × *c* of event time:

| Run | Compression (event time ÷ wall time) | Exact reads | Staleness p50 (event time → wall time) | Late events |
|---|---|---|---|---|
| speed-up 60, 4,000 events | 60 | **39.7 %** | 5 s → 83 ms (one snapshot) | **0** |
| speed-up 300 | 301 | 0.3 % | 15 s → 50 ms | **0** |
| 2,000/s | 2,238 | 0.5 % | 80 s → 36 ms | **0** |
| 5,000/s, 1 scorer | 5,410 | 7.5 % | 250 s → 46 ms | **0** |
| 5,000/s, 2 scorers | 5,460 | 1.1 % | 455 s → 83 ms | **3** |

- Measured in wall time, the aggregator stays **36–83 ms** behind (median) at every load,
  including 5,000/s. In real time (c = 1) that is 0.05 s + 2 s against a 5 s budget, so every
  read would be exact. A run that shows this directly needs about 1 transaction/s, so it was
  not run. At c = 60 the model predicts 3 s + 2 s = 5 s, right at the boundary, and the measured
  40 % exact (rest one snapshot behind) matches.
- **Late events.** These are events older than an already-published watermark. They break
  exact parity for later snapshots and are counted, not hidden.
  - Before the wall-clock grace existed, the 2,000/s run had **7,146**.
  - With it, every run had 0 except the most contended one (2 scorers at 5,000/s), which had
    3. There, delivery skew between partitions exceeded 50 ms. The grace is a parameter
    (`idle_grace_s`).
- The first watermark design, idleness from a broker query every 200 ms, had 0 late events but
  only 1–6 % exact reads at the same rates. ADR-0016 records the sequence of designs.

## Phase 4: ensemble champion

The Phase 4 run (`make models`, [report](../reports/phase4/simulator/REPORT.md)) promoted the
stacked **ensemble** (hgb + mlp + autoencoder, logistic-regression stacker, isotonic
calibrator) under policy v2 (ADR-0018). Same machine; 5.5 of 7 GB swap in use.

### Model cost (component, from the experiment)

| Model | Batch scoring µs/row (1.1M test rows) | 256-row batch p95, 1 thread (serving gate) |
|---|---:|---:|
| logreg | 0.41 | 0.48 ms |
| mlp (NumPy forward pass) | 0.90 | 0.11 ms |
| hgb | 2.80 | 4.04 ms |
| ensemble | 3.83 | 4.44 ms |

### In-process scoring including the Redis round trip (pipeline), ensemble champion

`make bench-scoring`, same method as Phase 3; the timed path now includes the decision
policy. Raw result:
[`scoring-20261211T203112Z.json`](../benchmarks/results/scoring-20261211T203112Z.json).

| Batch | Calls | Per call p50 / p99 | Redis + features (p50) | Model (p50) | Mean per transaction | Throughput, one thread |
|---|---|---|---|---|---|---|
| 1 | 2,000 | **2.25 ms / 3.66 ms** | 0.44 ms | 1.71 ms | 2,382 µs | 420/s |
| 32 | 2,000 | 6.35 ms / 11.1 ms | 4.15 ms | 2.19 ms | 212 µs | 4,712/s |
| 256 | 54 | 32.4 ms / 216 ms | 27.2 ms | 5.16 ms | 156 µs | 6,410/s |

- **ARCHITECTURE §11 target** (p50 ≤ 1 ms, p99 ≤ 5 ms for one transaction): **p50 missed**
  (OI-7). The model step costs 1.71 ms at batch 1 against logreg's 0.46 ms. Most of that is
  scikit-learn's per-call overhead (HGB pipeline, stacker pipeline, isotonic calibrator) on a
  single row. The networks' NumPy forward passes are a small share.
- At batch 256 the model costs 5.2 ms against 0.9 ms with logreg, so one scorer's capacity
  falls from about 9,200 to about 6,400 transactions/s. The 216 ms p99 at batch 256 is
  Redis/feature time on a swapping host (54 calls), not the model.
- The end-to-end tables above were measured with logreg and have **not** been re-run with
  the ensemble (OI-1, OI-7).

## Phase 5: native inference engine (`rp_native`)

Measured 2026-12-12 on the same laptop, on the Phase 4 commit `3f93498` plus the Phase 5
working tree. Apple clang 21, `-O3 -ffp-contract=off`, no `-ffast-math`. One thread
everywhere. The host was swapping (3.6–3.75 of 4 GB swap in use), as for every earlier
phase. Targets and protocol were fixed beforehand in
[ADR-0019 §6](adr/0019-native-inference-engine.md#6-benchmarks-and-targets-fixed-before-measurement);
parity is in [ADR-0019's results](adr/0019-native-inference-engine.md#results-2026-12-12-appended-after-measurement-the-decisions-above-are-unchanged).

### Inference (component)

`make bench-inference` (`benchmarks/bench_inference.py`, which also drives the standalone
`rp_bench`). 8,192 rows drawn with seed 20261211 from the **validation** window, cycled.
2,000 warm-up and 20,000 timed single-row calls per run, 3 runs, median with min–max.
Raw result:
[`inference-20261212T001159Z.json`](../benchmarks/results/inference-20261212T001159Z.json).

Champion ensemble `9651adeeb0893424` (hgb + mlp + autoencoder, stacker, isotonic):

| Path | Single row p50 | p99 | p99.9 |
|---|---:|---:|---:|
| C++ standalone, `Engine::predict` | **11.0 µs** [10.9–11.0] | **13.6 µs** [13.6–17.3] | 15.2 µs |
| Python → `Engine.predict` (binding) | 11.7 µs [11.3–11.7] | 14.5 µs | 15.9 µs |
| Native scorer: `decide(predict_proba(x), x)` | 14.6 µs [14.2–14.7] | 17.3 µs | 18.0 µs |
| Python reference: same call | 1,527 µs [1,521–1,528] | 1,633 µs | 1,857 µs |

| Batch (rows/s, median run) | 1 | 8 | 32 | 256 | 1,024 |
|---|---:|---:|---:|---:|---:|
| native scorer | 67k | 94k | 109k | 110k | 110k |
| C++ standalone | 89k | 99k | 111k | 111k | 111k |
| Python reference | 657 | 5.1k | 16.8k | 54.9k | 74.6k |

Degraded T0 HGB `defd6a4073235e16`: C++ p50 4.0 µs / p99 6.5 µs; native scorer 7.3 / 9.8 µs;
Python 1,352 / 1,451 µs; ~220k rows/s native from batch 32.

- **§11 target "`rp_native` inference, one transaction, p99 ≤ 50 µs": met** (13.6 µs).
- Overheads above the C++ engine: the binding about 0.7 µs, the Python decision policy
  about 3 µs. Single-row speed-up on the serving call: 104× (ensemble), 185× (T0 HGB).
- 256-row batch (G5 gate, p95 ≤ 20 ms): 2.3 ms native against 4.7 ms Python.
- A first measurement before one optimisation
  ([`inference-20261211T235931Z.json`](../benchmarks/results/inference-20261211T235931Z.json))
  had native *batch* throughput below Python's at batch 1,024 (58k against 74k rows/s).
  Compact nodes and lockstep tree walks fixed it without changing any arithmetic (outputs
  bitwise identical), but made the small degraded model ~13 % slower per row. Details:
  [ADR-0019](adr/0019-native-inference-engine.md#one-optimisation-measured-before-and-after).

### In-process scoring including the Redis round trip (pipeline), native engine

`make bench-scoring ENGINE=native`, same method as Phases 3 and 4, 3 runs with the native
engine and one Python run in the same session for comparison. Raw results:
`scoring-20261212T001433Z.json`, `…001859Z.json`, `…002101Z.json` (native) and
`…001644Z.json` (Python), in `benchmarks/results/`.

| Batch | Engine | Per call p50 / p99 | Redis + features p50 | Model p50 | Throughput, one thread |
|---|---|---|---:|---:|---:|
| 1 | **native** (3 runs) | **0.386 ms** [0.375–0.406] / **1.29 ms** [1.22–1.32] | 0.36 ms | 21 µs | ~2,200/s |
| 1 | python | 2.83 ms / 5.97 ms | 0.60 ms | 2,012 µs | 314/s |
| 32 | native (median run) | 5.25 ms / 10.6 ms | 4.77 ms | 0.40 ms | 5,305/s |
| 32 | python | 6.31 ms / 10.2 ms | 4.12 ms | 2.18 ms | 4,793/s |
| 256 | native (median run) | 29.7 ms / 201 ms | 27.2 ms | 2.5 ms | 7,003/s |
| 256 | python | 32.6 ms / 211 ms | 27.4 ms | 5.2 ms | 6,386/s |

- **§11 target (p50 ≤ 1 ms, p99 ≤ 5 ms, one transaction): met in all three runs. OI-7 is
  closed** for the in-process path (Phase 4: p50 2.25 ms with the Python ensemble).
- The model is no longer the cost. Redis and feature assembly are 95 % of a one-transaction
  call and about 92 % of a 256-row batch. Further latency work belongs there (pipelining, the
  T1 Lua script), not in the engine.
- The Python run in this session (2.83 ms) was slower than Phase 4's (2.25 ms) on the same
  code path. Host contention varies run to run, which is why the native result is quoted as
  three runs.
- The end-to-end stream benchmark has still not been re-run with the ensemble (OI-1).

### `make demo` (observation, not a benchmark)

One run on 2026-12-12, clean `riskpulse-demo` project, demo models (logreg champion, T0 HGB
degraded) on a 5,000-customer population, simulator offering 500 events/s of an unseen one:

- The scorer kept up with the offered load once the simulator ramped up (499.5 scored/s,
  1-minute rate). It served both roles on the native engine.
- Memory at about 350/s: T2 66 MB, scorer 180 MB, persistence 149 MB, simulator 235 MB,
  Cassandra 1.15 GB, Kafka 366 MB. About 2.7 GB for the whole stack.
- Decision shares (of all traffic, fraud included, so not FPRs): 3.7 % review in the
  first minutes, while every card was new to the online state (the burn-in week that
  training excludes). After about 14 simulated days, the last 2 minutes showed 1.09 % review
  and 0.24 % decline over 60k transactions. The cold start is OI-6's mechanism, seen from the
  stream.

## Phase 6

Measured 2026-12-12 on the same laptop: 8 GB M3, swapping as in every earlier phase. The
Docker VM has 6 CPUs and 4.1 GB, shared with nothing else during these runs.

### Feature backfill: reference engine vs Spark (pipeline)

Both write the same `features.parquet`. Spark's output was compared with the reference's on
every row and column, **bit for bit** ([ADR-0023](adr/0023-spark-batch-backfill.md)).

- **Reference:** one Python thread on the host.
- **Spark 4.3.0:** local mode, `local[4]`, in `Dockerfile.spark`, with a 3 GB container
  limit, 4 CPUs and a 1.5 GB driver heap. Its wall time is from the job's manifest. It
  includes JVM start, the shuffle and publishing the file, and excludes the comparison.

| dataset | transactions | reference wall | Spark wall | parity |
|---|---|---|---|---|
| small (14 d, 3k customers) | 67,756 | 1.5 s | 26.7 s | identical |
| default (56 d, 50k), spec v3 | 4,465,717 | 187.9 s (23.8k rows/s) | 276.3 s (16.2k rows/s) | identical |
| fresh-v3 (77 d, 50k) | 6,114,697 | 228.2 s (26.8k rows/s) | 347.1 s / 356.6 s, two runs (17.4k rows/s) | identical |

Records: [`reports/phase6/spark/`](../reports/phase6/spark/).

- **Spark is slower on this machine,** by 1.5× on the full datasets. Every transaction
  passes through the reference engine in Python four times (once per entity), plus the
  Arrow serialisation in and out of the JVM. The reference uses one core and cannot use
  more. The Spark job's groups are independent, so it scales with executors. Local mode on 4
  cores of a swapping laptop is the configuration where that advantage cannot show. The
  numbers are reported as measured. Reaching the reference's speed would mean
  re-implementing features outside the reference engine, which would give up bit-identity
  (ADR-0023 §2).
- **The first fresh-v3 run was killed** by the container's 3 GB limit (exit 137). The
  backfill had already finished and published its output. The kill came afterwards, while
  the comparison was loading both 6.1M-row files whole. The comparison now streams one day
  at a time. It has a test that it catches a one-ulp change, a metadata change and a
  reordering. The whole job was then rerun inside the same limit.

### Drift monitor in the scorer (component)

`benchmarks/bench_drift.py`, profile from the default spec-v3 validation window, rows from
training days 14–20 with seed 20261212, window of 50,000 rows pre-filled, 32 features.

| version | on the scoring path, 1-row batch | p99 | work after the commit |
|---|---|---|---|
| first, inline ([`drift-20261212T021929Z`](../benchmarks/results/drift-20261212T021929Z.json)) | **117.8 µs** | 132.6 µs | none |
| as built ([`drift-20261212T022124Z`](../benchmarks/results/drift-20261212T022124Z.json)) | **0.29 µs** | 1.25 µs | 250 µs per 256 rows (0.98 µs/row); 375 µs with the PSI export (at most every 5 s) |

- **The first version updated the window inline,** inside `score()`. Its fixed per-call
  cost was dominated by per-column NumPy calls. On a one-row batch that is about 30 % of the
  0.386 ms single-transaction pipeline p50 measured in Phase 5. That was not acceptable, so
  it was changed rather than reported as a cost:
  - `observe()` on the scoring path now only keeps a reference to the batch's arrays;
  - the window is updated after the batch's outputs are acknowledged and its offsets
    committed, once 256 rows or 1 s have accumulated;
  - the counts are updated with one `bincount` across all columns.
- **What remains** is about 1 µs of throughput per row, and at most a 0.4 ms delay to the
  next poll once every 256 rows. `riskpulse_scorer_stage_seconds{stage="drift"}` exposes it.

## Phase 6b: retraining controller, rollback, drift experiment

All measured on the 8 GB M3 laptop (macOS 26.6), with Docker idle except where noted. Each
number is a single run unless *n* is given, so treat the times as indicative.

**Drift experiment** (`make drift-experiment`, [ADR-0027](adr/0027-controlled-drift-experiment.md)):
2,254 s (37 min 37 s) wall time, 346 % CPU.

| step | time |
|---|---|
| generate one arm (12.83M transactions, 161 days) | 47 s |
| backfill one arm (reference backfill) | about 8 min |
| bootstrap (train 2 families, select, calibrate, judge, register) | 51 s (once; cached for the other strategies, 12–13 s) |
| a retrain (`retrain step` with a fired trigger): train 2 families, shadow check, judge | 43–53 s (n = 18, scheduled) |
| the same retrain, training reused from the cache (triggered strategy, same day) | 13–14 s (n = 5) |
| a decision with no trigger (load the window, PSI, label metrics) | 2.9–3.5 s |
| a strategy's 10 decisions, scheduled / triggered / static | 407–433 s / 37–90 s / 80–98 s |
| fault injection, 7 bakes of up to 200,000 rows | 4 s in total |

Artifacts: 1.1 GB of features and 0.6 GB of transactions per arm, under `data/` (not
committed). 16 MB of registries under `models/exp6b/`.

**Bake guard, rows to a verdict.**
- **Gross faults** (permuted features; thresholds ×0.25, ×0.5, ×0.8) breach at the first
  check point, 50,000 rows. At this population's rate (about 79,700 transactions a day,
  50,000 customers) that is about 15 hours of traffic, so a busier deployment decides
  sooner in wall time.
- **Faults within the band** pass after the full 200,000-row bake.
- **Legitimate retrains** (post-hoc, 9 challengers) all pass, with ratios between 0.72 and
  1.30.
- **Caveat:** the paired check re-scores every row with the previous champion. That doubles
  scoring work in the guard process only, never on the scoring path.

**Hot reload.** Load and self-check of the champion and degraded pair from
`models/registry-v3` (native engine for both): **106 ms median, 122 ms p90, 134 ms max**
(n = 15, warm imports).
- A scorer polls the pointer every `--reload-every` seconds (default 2), between batches,
  so a promotion or rollback is served within about 2.1 s plus one batch.
- The old pair keeps serving if the load fails (unit-tested with a corrupted bundle).
- The live test (`tests/integration/test_rollback.py`) checks that the scorer follows; it
  does not time that path.

**Label audit** (`make label-audit`, [ADR-0025](adr/0025-operator-observable-labels-and-label-maturity.md)):
139 s to rebuild and verify the five fresh-v3 candidates and write the audit.

**Spark:** not re-measured in Phase 6b. The Phase 6 numbers above stand (OI-14).

## Phase 7: SageMaker model tier, locally (no AWS)

**Nothing here was measured on AWS.** No SageMaker endpoint or training job has run, so no
SageMaker latency or cost is claimed or estimated
([ADR-0029](adr/0029-sagemaker-model-tier.md)).

All measured on the 8 GB M3 laptop (macOS 26.6), Docker Desktop with a 4 GB VM. Another
project's containers were running at the time, so these are not idle-machine numbers.

### Model backends (`benchmarks/bench_backends.py`)

- **Run:** dev champion `094039e81676d58c` (`models/registry-v3`), native engine; one day of
  the experiment's control arm.
- **Shape:** sequential, one client, client-side latency.
- **Repetitions:** 3, each 2,000 single-row requests and 300 requests of 256 rows after
  warm-up.
- **Results:** [`reports/phase7/backends.json`](../reports/phase7/backends.json).
- **Ranges:** p50 and p99 are given as ranges across the 3 repetitions.

| backend | kind | 1 row p50 | 1 row p99 | 256 rows p50 | 256 rows p99 |
|---|---|---|---|---|---|
| in process (`InProcessBackend`) | component | 0.013 ms | 0.016–0.025 ms | 1.52–1.56 ms | 2.2–3.5 ms |
| HTTP, uvicorn in a local process | end-to-end, loopback | 0.21–0.22 ms | 0.67–0.76 ms | 2.63–2.70 ms | 4.9–7.4 ms |
| HTTP, the SageMaker image (`docker run … serve`) | end-to-end, loopback | 0.40–0.52 ms | 0.79–1.47 ms | 4.30–4.90 ms | 7.7–30.4 ms |

- **Agreement:** the container's scores against in-process on 1,000 rows: max |Δp| = **0**,
  identical decisions. This champion is isotonic, so its outputs are plateau values.
  - The contract test also covers a Platt-calibrated HGB, scored on macOS (host) and Linux
    (image); it holds ADR-0019's contract, |Δp| ≤ 1e-5.
- **What it says:**
  - The HTTP contract costs about 0.2 ms a request on loopback, and Docker Desktop's
    port forwarding about 0.2 ms more. That is 15–40 times the in-process single-row
    time.
  - At 256 rows, serialisation and transport add about 1.1 ms (process) to 3.4 ms (container) to 1.5 ms of scoring.
  - Keeping the Kafka scorer in-process (ARCHITECTURE §8) is the right default.
  - A real endpoint adds network distance, TLS and SageMaker's front end, none of which is
    measured here.
- **Tails:** the container's 256-row p99 varied from 7.7 to 30.4 ms between repetitions on
  this loaded machine. Treat its tail as unknown, not as 30 ms.
- **First run kept:** [`backends-run1-debug-logging.json`](../reports/phase7/backends-run1-debug-logging.json)
  ran before the entry point configured logging, so every request wrote a debug line. Its
  p50s are within the same ranges, and its tails were lower. The logging fix made no
  measurable difference.

### The `train` entry point in the image

`docker run … train`, capped at 2.5 GB, on the experiment's control backfill (1.1 GB,
mounted read-only as the `features` channel), `n_jobs` 2.

| as of day | outcome | wall time |
|---|---|---|
| 91 | promoted HGB: the same decision as the host's bootstrap | 57.9 s |
| 98 | no champion (G7: decline ratios 1.4054 and 1.2708) | 59.8 s |

**Cross-platform result.** The Linux image reproduced the macOS run's gate values exactly:
- primary metric: 0.91594 and 0.8704;
- G7 ratios: identical;
- the champion's scores on day 95 (87,630 rows): max |Δp| = 0, identical thresholds and
  decisions.

**The pickled bytes differ**, so the bundle IDs differ (`e6834a0d72a0e5b3` from the image,
`094039e81676d58c` from the host). A bundle ID identifies an artifact, not a model's
behaviour across platforms. The configurations also differed in `n_jobs` (2 against 4);
which of the two differences changes the bytes is not investigated.

### Policy v4 counterfactual replay ([ADR-0028](adr/0028-promotion-policy-v4-proposal.md))

`scripts/policy_v4_replay.py`, both burned arms, run with nothing else heavy:
- 18 sequential decisions;
- 7 fault bakes under two guards;
- 2,203 s (36.7 min) wall time;
- 97–145 s a decision.

## Phase 8: hardening (2026-12-12, commit `8396593` plus working tree)

**Host:** M3, 8 GB.
- **Swap:** 5.2–5.8 GB in use throughout. The Phase 8 numbers inherit every caveat about
  swapping in this file.
- **Other load:** another project's test containers (Postgres via Testcontainers) started
  at 17:21:54Z, after the stream benchmarks and during the T2 replay.

### Policy v4 independent validation ([ADR-0030](adr/0030-policy-v4-independent-validation.md))

`make v4-validation`:
- 2 arms × 2 policies × 3 strategies, plus 7 fault bakes;
- **3,587 s** wall time, with nothing else heavy running.

| stage | time |
|---|---|
| generate + backfill, per arm | 47 s + about 9 min |
| `scheduled` | 416–482 s |
| `static` | 78–98 s |
| `triggered` | 38–105 s (it reuses the scheduled training cache) |

### Chaos suite (`make chaos`, [chaos.json](../reports/phase8/chaos.json))

**Setup:** 15,780 transactions (5 simulated days) at 1,500/s, through T2 and 2 scorers. The
fault fires at one third of the records received.

| fault | lost | T0+T1 mismatches | over-counted | redelivered | degraded | first record after the fault | longest gap |
|---|---|---|---|---|---|---|---|
| scorer SIGKILL, replacement joins | 0 | 0 | 0 | 16 | 0 | 0.22 s | **11.3 s** |
| T2 SIGKILL, restart from checkpoint | 0 | 0 | 0 | 0 | 0 | 3.0 s | 3.0 s |
| `docker compose restart kafka` | 0 | 0 | 0 | 0 | 0 | 1.7 s | 2.4 s |
| `docker compose restart redis` | 0 | 0 | 0 | 0 | 7,707 | 1.1 s | 1.1 s |

- **Scorer kill:** the 11.3 s gap is `session.timeout.ms` (10 s). The killed member's
  partitions wait for it before they are reassigned.
- **Redis restart:** 7,707 degraded transactions is about 5 s of traffic. That is the
  circuit breaker's cooldown at 1,500/s.
- **Redeliveries:**
  - T0+T1 identical in all 39 measured over four runs;
  - T2 re-read: [ADR-0006 amendment](adr/0006-replay-safety.md#amendment-2026-12-12-phase-8-chaos-finding-what-a-replay-returns);
  - 0 decision changes.
- **One run per fault.** The redelivery counts vary from run to run: 5, 11, 16 and 23 for
  the scorer kill; 0 and 7 for the broker restart.

### Streaming, 5,000/s with 2 scorers (OI-1)

`benchmarks/bench_stream.py --events 300000 --rate 5000 --scorers 2`.
- **Champion:** the v3 HGB `094039e81676d58c` on the native engine.
- **Redis:** a dedicated instance with `maxmemory 768mb`, the same config otherwise. The
  development Redis was already full of earlier runs' keys (ADR-0031).

| run | scored (of 299,935) | lost | degraded | tx/s | e2e p50 | e2e p99 | e2e p99.9 | batch p99 | peak RSS T2 / scorers |
|---|---|---|---|---|---|---|---|---|---|
| [1](../benchmarks/results/phase8-5k-2scorer-20261212T171548Z.json) | 299,935 | 0 | 0 | 4,985 | 37 ms | 795 ms | 958 ms | 211 ms | 391 / 155, 181 MB |
| [2](../benchmarks/results/phase8-5k-2scorer-20261212T171848Z.json) | 299,935 | 0 | 0 | **4,808** | 1,660 ms | **5,756 ms** | 6,005 ms | 491 ms | 375 / 171, 169 MB |
| [3](../benchmarks/results/phase8-5k-2scorer-20261212T172154Z.json) | 299,935 | 0 | 0 | 4,991 | 146 ms | 1,199 ms | 1,330 ms | 386 ms | 417 / 178, 153 MB |

- **Correctness held in every run.** Latency did not.
  - Run 2 scored 4,808/s against a 5,000/s producer, with a median end-to-end latency of
    1.7 s: it was behind for most of the run.
  - The median p99 is 1.2 s.
- **The spread** (795 ms to 5.8 s) is larger than any effect worth measuring, and it
  coincides with the host's swap. OI-1 stays open: it needs a host that is not swapping.
- **Redis:** 155–157 MB per run, released afterwards.
- **Invalid run, kept for the record:**
  [`phase8-5k-2scorer-INVALID-redis-saturated-…`](../benchmarks/results/phase8-5k-2scorer-INVALID-redis-saturated-20261212T171224Z.json).
  It ran on the development Redis at 135 MB: full at about 15 s, then 55,882 degraded.

### T2 replaying a backlog (OI-9, [t2-replay-memory.json](../reports/phase8/t2-replay-memory.json))

**Setup:** T2 from the earliest offset of the development `txn.raw`: 2,256,553 events from
several interleaved simulator runs. Fresh group and namespace, dedicated Redis.

**Result:**
- **Process:** finished in 145 s, exit 0.
- **Memory:** peak RSS **481 MB**. Redis reached 31.7 MB.
- **Caveat 1, dropped events:** 1,748,520 events were dropped as **late**, because the
  runs' event times overlap. State was built from about 508k events, so this is not the
  full single-population replay OI-9 asks for.
- **Caveat 2, RSS is a lower bound:** RSS under swap undercounts the working set. The series
  dips to 13 MB while idle.
- **Action:** the T2 container limit is raised from 512 MB to 768 MB. 481 MB was within 6 %
  of the old limit.

### Redis cost per transaction (ADR-0031)

| item | size |
|---|---|
| seen key | 297 B mean |
| card-state key | 413 B mean |
| `used_memory` growth, T1 only | 433 B per transaction |
| `used_memory` growth, full pipeline with T2 versions | about 530 B per transaction |

**At `maxmemory`,** every T1 call fails with `OutOfMemoryError`. Shown directly: with 1 MB
of headroom, 21 batches succeeded and 69 failed.

### Not run

**A 1-hour memory-leak soak.**
- RSS series and slopes are now recorded by `bench_stream.py`.
- On this host RSS swings with swap: T2 went from 424 MB to 13 MB to 420 MB within one
  replay. A leak slope measured here would not mean anything.
- Recorded in LIMITATIONS.

## Final stabilization (2026-12-12, commit `1fe2415` plus working tree)

**Host:** M3, 8 GB, 5.7–6.3 GB of swap in use. **Other load:** another project's 11
containers (about 1.0 GiB) ran throughout, inside the same 3.8 GiB Docker VM.

### In-process scoring with the decision memo (ADR-0032)

`benchmarks/bench_scoring.py --dataset data/sim/default --registry models/registry-v3`:
- **Model:** the v3 HGB champion `094039e81676d58c` on the native engine.
- **Warm-up:** 151,703 transactions.
- **Timed path:** Redis features → model → **decision memos** (`SET NX`, a second
  pipelined round trip).

Three runs, per call, in µs:

| batch | run | total p50 | total p99 | features + Redis p50 | model p50 | memo p50 | memo p99 |
|---|---|---|---|---|---|---|---|
| 1 | [1](../benchmarks/results/scoring-20261212T203137Z.json) | 465 | 2,349 | 295 | 18 | 144 | 1,104 |
| 1 | [2](../benchmarks/results/scoring-20261212T203345Z.json) | 404 | 987 | 255 | 18 | 130 | 349 |
| 1 | [3](../benchmarks/results/scoring-20261212T203536Z.json) | 400 | 950 | 251 | 17 | 130 | 354 |
| 32 | 1 | 5,086 | 9,418 | 4,271 | 238 | 561 | 1,501 |
| 32 | 2 | 4,971 | 8,373 | 4,182 | 231 | 542 | 1,467 |
| 32 | 3 | 5,019 | 9,977 | 4,215 | 233 | 549 | 1,636 |

- **Target met:** for one transaction the median of the three runs is p50 **404 µs** and p99
  **987 µs**, against targets of 1 ms and 5 ms.
- **Memo cost:** 130 µs at p50 for one transaction, about **32 %** of the call, because it
  is a whole extra round trip. For a batch of 32 it is about **11 %**.
- **Not comparable to Phase 5:** the 386 µs / 1.29 ms there was the spec-v2 ensemble
  without a memo.
- **The stream benchmark was not re-run with the memo.** The 5,000/s figures above predate
  it. At 5,000/s with batches of about 30, the memo adds about 0.5 ms per micro-batch.

### Chaos suite with replay identity (final runs)

- **Runs:** [`reports/final/chaos.json`](../reports/final/chaos.json) (all four faults),
  plus two more scorer-kill runs
  ([run 2](../reports/final/chaos-scorer-kill-run2.json),
  [run 3](../reports/final/chaos-scorer-kill-run3.json)).
- **Setup:** as in Phase 8.

| fault | lost | redelivered | identical to first | T0+T1 mismatches | degraded | longest gap |
|---|---|---|---|---|---|---|
| scorer SIGKILL (3 runs) | 0, 0, 0 | 12, 13, 8 | **33 of 33** | 0 | 0 | 11.2–11.4 s |
| T2 SIGKILL | 0 | 0 | — | 0 | 0 | 3.0 s |
| broker restart | 0 | 0 | — | 0 | 0 | 3.5 s |
| Redis restart | 0 | 0 | — | 0 | 7,590 | 0.8 s |

- **Every redelivery arrived 95,000–203,000 s of event time late,** far beyond T2's 15-minute
  version retention. This is an artefact of time compression.
- **Phase 8, the same case:** T2 differed in 16 of 16 replays.
- **Now:** every replay re-emits the first record, T2 included, in 33 of 33. The broker
  restart produced no redeliveries in this run, so the broker path's replay identity rests
  on the integration crash test.
- **A failure found on the way, and fixed.** The first final run **failed the broker
  restart**. After the restart the broker spent about 2.3 s loading its group coordinator,
  under memory pressure and with thousands of old consumer groups. Both scorers' synchronous
  offset commits got `COORDINATOR_LOAD_IN_PROGRESS`, a transient error, and both processes
  exited, so nothing more was scored.
  - **Cause:** this predates this pass. Earlier runs passed only because the coordinator
    loaded faster.
  - **Fix:** `kafka_util.commit_sync` retries the transient coordinator and transport errors
    with backoff, for up to 30 s, in the scorer and the persistence writer. Other errors
    still raise, and redelivery stays idempotent.
  - **Result:** the re-run's scorer logs show two `commit_retry` warnings, then recovery:
    first record 1.8 s after the restart.
  - **Kept:** the failing run's partial output, outside the repository (`build/`).

### Redis namespace purge (OI-23)

`riskpulse infra purge-namespace 2-35179eb398 --execute`:
- **Removed:** 400,342 keys;
- **Redis `used_memory`:** 148.7 MB → 1.3 MB;
- **Record:** [`reports/final/redis-purge-spec-v2.json`](../reports/final/redis-purge-spec-v2.json),
  with the checks made first.

### Not re-run in this pass

- **The 5,000/s stream benchmark** (see above).

### `make demo`, end to end on spec v3

First run (the table), after the other project's containers had stopped (Docker VM 4.1 GB, nothing
else in it). Summary: [`reports/final/demo-spec-v3.txt`](../reports/final/demo-spec-v3.txt).

| measure | value |
|---|---|
| scored (first minute) | 5,818 transactions, 85.1/s |
| decisions | approve 97.94 %, review 1.98 %, decline 0.09 % |
| engine | native for champion and degraded model; parity 6.7e-16 and 0 |
| p99 (1 min) | model 0.733 ms; batch 88.95 ms |
| persisted | `score_log_by_txn` 5,701 rows |
| scorer errors, replays | none, none |

- **What it shows:** the whole system, from an empty compose project, works on the current
  code: memo writes, the score log and the native engine.
- **What it does not show:** throughput or latency. The summary is read as soon as
  transactions are scored, so the figures cover a warm-up minute at a low rate. The batch
  p99 includes waiting for a batch to fill at that rate.
- **Scored against persisted (5,818 against 5,701): lag, confirmed.** The two counters are
  read at one instant, and the writer consumes `txn.scored` in batches.
  - **Second run** ([`demo-spec-v3-drain.txt`](../reports/final/demo-spec-v3-drain.txt)):
    streamed 67,334 transactions, stopped the simulator and drained.
  - **During the stream:** the host swapped (6.6 GB of swap in use). The writer fell up to
    30,000 rows behind, then the scorer, T2 and the writer each exited once when Kafka's
    coordinator stayed unreachable past the 30 s commit deadline. Docker restarted them.
  - **After the drain:**
    - every consumer group had lag 0;
    - `score_log_by_txn` held all 67,334 transactions, plus 500 redelivered rows;
    - all 500 matched their first row;
    - every transaction's first row is the original.
  - **The same run as a performance figure:** not usable. Its summary showed a batch p99 of
    5,000 ms and a model p99 of 23.65 ms, which is the host swapping, not the system.
