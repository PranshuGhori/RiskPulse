# ADR-0023: Spark batch backfill, entity-partitioned and bit-identical to the reference

- **Status:** accepted
- **Date:** 2026-12-11 (Phase 6)
- **Relates to:** [ADR-0009](0009-feature-semantics-and-point-in-time-correctness.md) (the
  reference engine is the executable specification) and
  [ADR-0016](0016-online-feature-path.md) (which deferred Spark). This retains Spark for
  distributed batch processing, as the owner directed.

## Context
The reference backfill replays every event through one single-threaded Python engine. It
is correct by construction, because point-in-time correctness comes from replay rather than
joins. But it runs on one core, at about 21k events/s on the default dataset
(4.47M transactions, 220 s). That is fine at this size. It is the part of the batch path
that cannot grow with more cores or more machines.

A distributed backfill is the classic source of training/serving skew: the features get
written a second time as joins and window functions, and they disagree with the online path
in the edge cases. Here the online path already shares its transforms with the reference
engine (ADR-0016) and is parity-tested bit for bit. A Spark job that re-implemented the
features would bring back exactly the skew that design removed.

## Decision

### 1. Partition by entity, replay with the reference engine
Every feature column of a transaction is a function of one entity's events, in canonical
order:

| entity | events | columns |
|---|---|---|
| card | its transactions | T0 (8), T1 (18), `card_log_count_7d`, `card_log_amount_7d` |
| merchant | its transactions and the labels reported on them | `merchant_log_count_1h`, `merchant_cb_rate_30d` |
| device | transactions with it | `device_cards_24h` |
| IP | transactions from it | `ip_cards_24h` |

For T1, this holds because T1 is per-card sequential state. For T2, it holds because every
query depends only on the *set* of the queried entity's events with timestamp at or before
the snapshot anchor. This was already a design property of `T2State`, because the stream
aggregator relies on it (ADR-0016). Labels need one more step. In the reference, labels are
delivered once `label_ts ≤ event_ts` and applied once `label_ts ≤ ref`, and since
`ref < event_ts` the applied set is exactly the labels with `label_ts ≤ ref`. Feeding a
merchant's sorted labels before its transactions therefore gives the same result.

The job (`riskpulse.features.spark_backfill`) groups transactions by each entity. Merchant
groups are cogrouped with labels. Each group is replayed with `applyInPandas` by **the
reference `FeatureEngine` itself**, through the same transforms:
- card groups use `on_transaction`;
- merchant, device and IP groups use `on_transaction_t2`, the T2 half of the same method.

The four column sets are joined on `txn_id`, and a transaction with no device or IP gets 0,
as the spec says. The supervision columns are attached by join: first label time, and ground
truth. The plan itself is in `riskpulse.features.partitioned`, with a single-process runner
that tests it without a JVM. An import-time guard requires every feature in the spec to be
owned by exactly one entity, so a new feature cannot be silently dropped from the plan.

### 2. Bit-identical, not within tolerance
Both paths run the same Python code on the same Python floats, so no tolerance is needed
and none is granted. `riskpulse features compare` (and `backfill-spark --check-against`)
requires every row to match: the same order, equal metadata and supervision columns, and
every float32 feature equal **bit for bit**. Spark SQL is used only for grouping, joins and
`unix_millis` on millisecond timestamps (exact). No Spark expression computes a feature
value. Recomputing features in Spark SQL would make bit equality impossible: for example,
the JVM's `Math.log1p` is not guaranteed to round like the C library's.

The output is published like the reference's: one `features.parquet` in canonical order with
the same schema, one row group per day and an atomic rename. Everything downstream is
unchanged. The manifest records `"backfill_engine": "spark"`.

### 3. Refuse, don't approximate
- **Duplicate `txn_id`s** are refused before any work. The reference would replay them in
  order, and a join on `txn_id` cannot represent that.
- **Fraud rows** with a duplicated `txn_id` in the ground truth are refused too.

### 4. Runtime
- **Docker:** PySpark 4.3 needs a JRE 17 or 21, and this machine has none. `Dockerfile.spark`
  (python:3.12-slim-bookworm, `openjdk-17-jre-headless`, the `spark` extra; 2.07 GB) runs the
  job in local mode. The working tree's source is mounted, so the image holds only the JRE
  and dependencies.
- **Make targets:** `make spark-image`, `make spark-test` (small dataset, bit-for-bit
  against its reference) and `make backfill-spark DATASET=…`.
- **CI:** a `spark` job uses `actions/setup-java` (Temurin 17) and runs the parity test on a
  tiny generated dataset. Elsewhere the test is skipped when no working `java` is found;
  macOS's `/usr/bin/java` stub is detected.
- **Local mode is a configuration, not the design.** `--master` accepts a cluster URL.
  Nothing in the plan assumes one machine.

## Measured
See [BENCHMARKS](../BENCHMARKS.md#phase-6) for the conditions.

| dataset | rows | reference (1 thread) | Spark (local, 4 cores, 3 GB container) | parity |
|---|---|---|---|---|
| small (14 days, 3k customers) | 67,756 | 1.5 s | 26.7 s | identical |
| default (56 days, 50k customers) | 4,465,717 | 187.9 s | 276.3 s | identical, every row and column |
| fresh-v3 (77 days, 50k customers) | 6,114,697 | 228.2 s | 347.1 s and 356.6 s | identical, every row and column |

The first fresh-v3 run was killed at the 3 GB limit by the *comparison*, which loaded both
files whole. The backfill itself had already been published. The comparison now streams
one day at a time and is tested against a one-ulp change, so it cannot pass vacuously. The
job was rerun whole within the same limit.

## Consequences and trade-offs
- **Work is duplicated for correctness.**
  - Card groups run the full engine, including T2 over the card's own events, which the plan
    then discards.
  - Merchant, device and IP groups run only T2.
  - Every transaction passes through Python four times, plus the Arrow round trips.
  - The job is therefore **slower than the reference on one machine at these sizes**. What it
    buys is horizontal scale: the reference cannot use a second core, and each Spark group is
    independent. That trade-off is accepted. Measured honestly above, local mode on a laptop
    is not where Spark pays off.
- **Skewed entities bound the parallelism.** The largest group is a busy merchant or a
  shared IP. Each group is replayed on one core, so its replay time is the floor on wall
  time.
- **pandas 3.** PySpark 4.3 warns that pandas ≥ 3 is "not yet fully supported". The project
  pins one pandas (3.1.2). The group functions use only string, integer, float and boolean
  columns and normalise missing strings explicitly (pandas 3 represents them as NaN). The
  bitwise parity check runs in CI and on every `--check-against` run, and it is the guard. If
  PySpark's pandas path ever changed a value, parity would fail rather than silently pass.
- **A second implementation of grouping, not of features.** If the spec gains a feature that
  depends on two entities at once (say, card × merchant), the import-time guard fails, and
  that feature would need its own entity key in the plan.

## Alternatives considered
- **Features as Spark SQL window functions.** This is the conventional approach. It is
  rejected because it re-implements the spec, and exact equality is unattainable with JVM
  math.
- **Partition by time with state checkpoints.** This would mean replaying day *d* from a
  snapshot of day *d−1*. Parallelism is limited by sequential dependence across days, and
  state would have to be serialised between tasks. Entity partitioning has no cross-task
  state at all.
- **Multiprocessing without Spark.** The same plan runs in `replay_partitioned` with pandas.
  A process pool would be simpler on one machine, but the owner's direction is to keep Spark
  for distributed batch processing, and Spark gives the shuffle, spill and cluster path for
  free.
