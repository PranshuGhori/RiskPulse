# ADR-0020: Promotion policy v3, with single-transaction latency and threshold stability

- **Status:** accepted
- **Date:** 2026-12-11. Written during Phase 5, before policy v3 was applied to any data. It is
  applied only to datasets with no burned windows (§4).
- **Amends:** [ADR-0015](0015-model-promotion-policy.md) (policy v1) and its v2 extension in
  [ADR-0018](0018-deep-models-ensemble-and-decision-rules.md) §4. Gates G1–G5 are unchanged.
- **Closes the design half of:** open issues OI-6 (2) and OI-7 ("a single-row latency check
  in the serving gate, by ADR, prospectively") in [PLAN.md](../PLAN.md).

## Context
Policy v2 promoted the stacked ensemble. Two properties it never checked showed up afterwards:

1. **Single-transaction latency.** G5 measures a 256-row batch (p95 4.4 ms against 20 ms).
   The scorer usually sees micro-batches of one to a few transactions, and on one row the
   ensemble's Python path missed the §11 in-process p50 target (OI-7).
2. **Threshold stability.** Thresholds are fitted on the validation window and then frozen
   until the next retrain. On the burned test window, the ensemble's review threshold
   realised 1.18 % FPR against a 1 % budget. The autoencoder's input drift drove it
   (`card_age_days`, OI-6). Nothing in v2 looks at the data after the validation window, so
   nothing could have caught that before deployment.

Both checks must be fixed **before** they are applied. Both were motivated by results on the
burned test window. A gate tuned to the result it was meant to catch would be test-driven
selection by another route. The parameters below therefore come from the operating budgets
in ARCHITECTURE §11 and from statistical power, not from the Phase 4 numbers. §4 keeps them
away from the dataset that motivated them.

## Decision

### 1. G6: single-transaction serving latency
- **What is timed:** `decide(predict_proba(x), x)` for one row, on the engine that would
  serve the bundle: `auto` selection, so the native engine when it compiles and passes its
  load-time self-check ([ADR-0019](0019-native-inference-engine.md) §5), otherwise Python.
  One thread, 200 warm-up calls, then 3,000 timed calls cycling through validation rows.
- **Pass:** p50 ≤ **0.5 ms** and p99 ≤ **2.0 ms**.
- **Derivation:** §11 allows p50 ≤ 1 ms and p99 ≤ 5 ms for in-process scoring, including the
  Redis round trip. Phase 3 measured the round trip plus feature assembly at p50 0.44 ms and
  p99 1.58 ms ([BENCHMARKS](../BENCHMARKS.md#phase-3-streaming-path)). That leaves p50 0.56 ms
  and p99 3.4 ms for the model and the decision. The gate is rounded down to 0.5 ms and 2.0 ms
  for headroom, which is why the p99 has the wider margin: it is the one most exposed to the
  host.
- **The engine is part of the result.** The gate's record names the engine. A bundle that
  passes only with the native engine is served natively. If the engine later becomes
  unavailable, serving falls back to Python and exports that, and the latency SLO alert
  (Phase 6) is what notices.
- Latency is a property of the host. The record carries the host description, and selection
  runs on one host per run.

### 2. G7: threshold stability
- **Window:** the *stability window* `S` is the 7 days that begin **7 days after** the
  validation window ends. That is the "gap of at least a week" OI-6 asked for. It mirrors a
  threshold still in service a week after it was fitted, for example when a retrain is
  skipped by the cooldown of Phase 6's controller. Labels are as of the cutoff, and `S` ends
  at least 7 days before it. That is the same maturity the validation window has under the
  Phase 2–4 layout, because realised FPR on immature labels counts unreported fraud as false
  positives.
- **What is measured:** the bundle's own decision policy, thresholds and escalation rules
  together, exactly as serving applies them, on every row of `S`. Then the realised FPR on
  as-of legitimate rows at the review operating point (decision ≥ REVIEW) and at the decline
  operating point (decision = DECLINE).
- **Pass:** review FPR ≤ **1.25 × 1 %**, decline FPR ≤ **1.25 × 0.1 %**, and `S` holds at least
  **100,000** legitimate rows. With fewer rows the gate is *not evaluable* and fails closed.
- **Derivation:** the review threshold sizes an analyst queue. A queue planned for the budget
  plus 25 % absorbs a week's variation; anything beyond that is an operational incident, not
  noise. Statistically, at 100,000 legitimate rows the standard error of a 1 % FPR is
  0.031 percentage points, and of a 0.1 % FPR 0.010 points. Those are 8 and 2.5 standard errors
  below the 0.25 and 0.025-point tolerances, so a model whose thresholds hold will not fail
  by chance. The simulator produces about 500,000 legitimate rows a week.
- **Disclosure:** the 1.25 factor was chosen knowing that the Phase 4 champion realised
  1.18 % review FPR on the burned test window and the autoencoder alone 28–37 %. That is why
  §4 forbids applying v3 to that dataset.
- G7 applies to first selection, as a feasibility condition like the serving gate. It applies
  to challenges as a gate. It applies to the degraded model too, with its own policy.

### 3. Data layout for policy v3
A v3 run needs a stability window, so the dataset needs about three more weeks than the
Phase 2–4 layout (days, `[start, end)`):

```
burn-in [0,7) | train [7,35) | valid [35,42) | unused [42,49) | stability [49,56) | maturity gap [56,63) | test [63,77)
                                                                                                         ^ label cutoff 63
```

The selected bundle is the one evaluated. It is not refitted on later data. A consequence is
that the model scored on the test window is four weeks older than the cutoff. Test results
are therefore pessimistic about staleness, which is the safe direction.

### 4. Where v3 applies, and versions
- `POLICY_MAJOR = 3`. The version hash covers the new fields. The v2 policy stays available,
  with its original hash `2-c6f3f8672e`, so the committed Phase 4 records can be reproduced
  (`riskpulse train baselines --policy 2`).
- v3 is the default for new runs, but it refuses a split without a stability window. It
  fails before training, with a message, rather than silently skipping G7.
- **v3 is applied only to datasets with no burned window.** The first v3 run is the
  fresh-seed dataset of OI-6 step 3, with feature spec v3. Its test window is opened once, and
  the ledger records it. Applying v3 to the default dataset would use a window whose results
  motivated the gate. The ledger and this ADR forbid it.

## Consequences
- A bundle can no longer be promoted on validation metrics alone if its thresholds drift
  within a fortnight, or if it cannot score one transaction within the latency budget on the
  engine that would serve it.
- A v3 run costs three more weeks of simulated history and one more window load.
- G6 makes the native engine part of model selection: a family without native support has to
  meet the budget on the Python path.
- The Phase 4 ensemble is **not** re-judged under v3 on the default dataset. Whether it
  survives v3 is answered by the fresh-seed run, and that answer is not predicted here.

## Versions (recorded at implementation, 2026-12-12)
- v3: `3-3657b0aef2` (`riskpulse.ml.promotion.POLICY_V3`). v2 is unchanged at `2-c6f3f8672e`.
  The unit tests pin both hashes, so an edit to either policy fails CI until it is recorded.
- No v3 decision exists yet. The first will be the OI-6 fresh-seed run.
- For context only, not as a G6 result: the Phase 5 component benchmark measured the
  serving call `decide(predict_proba(x), x)` for the Phase 4 ensemble at p50 14.6 µs and p99
  17.3 µs on the native engine, inside the G6 budget (0.5 / 2.0 ms). On the Python path it
  was 1.53 / 1.63 ms, so the p50 would fail G6. That is the case §1 describes, where serving
  without the native engine is not good enough for this model. G6 itself is measured inside a
  v3 run, on the candidate it judges.
