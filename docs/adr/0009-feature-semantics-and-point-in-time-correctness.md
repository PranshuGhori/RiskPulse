# ADR-0009: Feature semantics, point-in-time correctness and the reference engine

- **Status:** accepted (implemented in Phase 2; the online implementation in Phase 3 must match it)
- **Date:** 2026-12-11

## Context
The most common way a fraud model looks good offline and fails in production is
**training/serving skew**: training features are computed by a batch job (SQL, Spark
as-of joins) that differs subtly from the online code. Typical differences:

- a window includes the current transaction offline but not online;
- an aggregate "as of the transaction" accidentally includes events from later the same
  day, or labels that had not yet arrived;
- online cross-entity aggregates lag, but the offline ones are exact.

Each of these is **leakage**. The model learns from information it will not have at
scoring time.

## Decision

### 1. One executable specification
`riskpulse.features.engine.FeatureEngine` is the specification of every feature. It
processes the event stream in canonical order and emits a transaction's features from
the state *before* the transaction is applied. The offline backfill replays history
through this same engine. Point-in-time correctness then holds by construction, with no
hand-written as-of joins. The Phase 3 online path (Redis/Lua for T1, Spark for T2) and
the Phase 5 C++ engine are **parity-tested** against it, not specified separately.

### 2. Semantics (spec.py)
- **Canonical order** is `(event_ts, txn_id)`. Labels are fed before any transaction with
  `event_ts >= label_ts`.
- **T0** uses the transaction only.
- **T1** (card) uses the card's events strictly before this one in canonical order. That is
  exactly the state the scorer holds, because Kafka keys by card, so each card is ordered
  within one partition.
- **T2** (device/IP/merchant aggregates, card 7-day, chargebacks) uses only events and
  labels with timestamps `<= t - staleness` (10 s, the T2 freshness SLO in ADR-0008),
  and windows are anchored at `t - staleness`. Training therefore sees T2 exactly as stale
  as serving will. A model cannot learn to rely on freshness the online system cannot
  deliver.
- **Windows** are time buckets: k buckets of width B (10 min = 10 x 1 min, 1 h = 12 x 5 min,
  24 h = 24 x 1 h, 7 d = 7 x 1 d). Redis hashes implement the same definition, so the
  bucket-edge approximation is *identical* online and offline rather than "close".
- **Bounded state**: recent-merchant, device and country sets are capped LRU lists (32 / 8 / 8).
  The exact 1-hour distinct-merchant list is pruned to its window. Online memory per card
  is therefore O(1).
- **Labels feed exactly one feature**, `merchant_cb_rate_30d`: chargebacks against the
  merchant in 30 days divided by its transactions, Bayesian-smoothed towards a 0.2 % prior
  with strength 500. A label never affects its own transaction's features. To support this, `LabelEvent`
  gained an optional `merchant_id`: an additive, backward-compatible contract change
  (ADR-0004), with Cassandra migration 0002.
- **`FEATURE_SPEC_VERSION`** is a content hash of the feature list *and* every parameter
  above. Models record it, and the registry refuses to load a bundle built for another
  version (ADR-0007).

### 3. Engine choice for offline backfill
The Phase 2 backfill is the Python reference engine, single-threaded, not Spark.

## Alternatives considered
- **Spark (or SQL) as-of joins for offline features.** This is the usual approach and it
  scales out. But it would be a *second* implementation of every feature, whose
  equivalence to the online path would have to be shown rather than assumed. The host
  has no JDK, and a Spark driver plus executors costs more than 2 GB on an 8 GB machine
  that is already swapping. Phase 3 still introduces Spark for streaming T2, and that
  Spark job is checked against this engine on the same replay (parity test), which keeps
  the benefit without the risk.
- **Exact sliding windows.** These need per-event timestamps per entity (unbounded online
  memory) and cannot be expressed as Redis hash increments. Buckets are the standard
  production compromise, and making both sides use the same buckets removes the skew.
- **No T2 lag offline ("best-case features").** This gives higher offline metrics and a
  model that degrades the moment the stream job falls behind. Rejected.

## Consequences
- Tested properties (tests/unit/features/test_point_in_time.py):
  - perturbing or deleting any future event leaves earlier features unchanged (property
    test);
  - T2 visibility flips exactly at the staleness boundary;
  - a label changes only `merchant_cb_rate_30d`, and only for transactions at least
    `label_ts + staleness` later;
  - redelivered `txn_id`s return the original vector without changing state;
  - bucket windows match a brute-force count.
- Measured (component level, ADR-0014): about 20 µs/event on a 2-week replay and about
  52 µs/event over the full 56-day default dataset, where engine state for about
  60 k cards plus memory pressure on this host dominate. A 4.47 M-event backfill takes
  about 4 minutes. That is adequate for Phase 2. The C++ engine (Phase 5) targets this
  hot path.
- Python backfill does not scale to billions of events. When that matters, the Spark
  T2 job (parity-tested) becomes the backfill engine for T2 features, and T1 replays per
  card partition in parallel.
