# ADR-0019: Native inference engine (`rp_native`) and its parity contract

- **Status:** accepted
- **Date:** 2026-12-11. Written at the start of Phase 5, **before** the engine existed. The
  tolerances, targets and measurement protocol below are fixed before any native number was
  measured.
- **Relates to:** [ADR-0007](0007-model-versioning-and-rollback.md) (bundles),
  [ADR-0014](0014-benchmark-taxonomy.md) (benchmark taxonomy),
  [ADR-0018](0018-deep-models-ensemble-and-decision-rules.md) (NumPy serving of the networks),
  open issue OI-7 in [PLAN.md](../PLAN.md).

## Context
The Phase 4 champion is a stacked ensemble: gradient-boosted trees, an MLP with an MCC
embedding, and an autoencoder, combined by a logistic-regression stacker and calibrated. On one
transaction, in-process scoring including the Redis round trip has p50 2.25 ms against the §11
target of 1 ms (OI-7). Model time is 1.71 ms of that. Almost all of it is per-call overhead:
input validation in scikit-learn, its thread-pool dispatch, and NumPy's allocation of small
temporaries. The arithmetic itself is roughly 10k tree-node visits plus 17k multiply-adds.

Three things must not change while that time is removed:

1. **What the model computes.** The Python path is the reference. A faster engine that scores
   differently is a different model, and it would be serving thresholds fitted to another one.
2. **What the registry stores.** Bundles are immutable, content-hashed pickles
   (ADR-0007). A second artifact per model would need its own lifecycle and rollback.
3. **Fallback.** Serving must keep working where the engine is not built, for an unsupported
   model family, or if the engine disagrees with the reference.

## Decision

### 1. Scope: model inference, from the feature vector to the calibrated probability
`rp_native` computes `Scorer.predict_proba(X)` for these families. That is everything the
Phase 4 champion, the degraded model and the incumbent need:

| Component | Python reference | Native |
|---|---|---|
| `hgb`, `hgb_t0` | `HistGradientBoostingClassifier` behind an `OrdinalEncoder` for MCC | the node tables, categorical bitsets and known-category bitsets of each predictor, walked as scikit-learn's `_predict_one_from_raw_data` walks them; leaf values summed in iteration order onto the baseline; `expit` |
| `logreg` | `StandardScaler` + one-hot MCC (`min_frequency`, unknown ignored) + `LogisticRegression` | per-column mean and scale with the reference's float32 rounding; an MCC contribution table computed by the encoder itself (unknown = 0) |
| `mlp`, `autoencoder` | the NumPy forward pass of ADR-0018 | the same float32 standardise-and-clip, the vocabulary lookup, dense layers in float32 |
| stacker | `StandardScaler` + `LogisticRegression` over `logit(p)` / `log(AE error + 1e-6)` | same transforms, float64 |
| calibrator | none / Platt / isotonic (`np.interp` after clipping to the fitted range) | the same, including `np.interp`'s edge rules and the final clip to [1e-6, 1 − 1e-6] |

Out of scope:
- **Random forest, isolation forest, rules, prior and `amount_lr`.** None of them is serving or
  eligible ahead of the supported families. They score on the Python path. If one is ever
  promoted, the scorer falls back to Python and reports it (§5); it does not fail.
- **The decision policy** (thresholds and escalation rules). It stays in Python: it costs
  microseconds and is model-independent, and keeping one implementation of it removes a
  parity surface.
- **Feature assembly.** The §11 row "rp_native features + inference" is re-scoped to
  inference. Phase 3 measured the Redis round trip plus feature assembly at p50 443 µs, and
  that time is dominated by the network round trip, which C++ cannot remove. Moving T0
  feature code to C++ would create a third implementation of the feature spec, next to the
  reference engine and the Redis Lua, each needing parity tests. That is a correctness risk
  bought for a small part of the budget. It is reconsidered only if a measurement shows
  assembly, not the round trip, dominating.
- **ONNX Runtime and Treelite** as reference points (PLAN Phase 5). They would add two heavy
  runtime dependencies to answer "how far is this from a general-purpose runtime", which no
  decision here depends on. Deferred, not rejected.

### 2. Artifact: compiled from the bundle at load time, never stored
The registry is unchanged. When the scorer loads a bundle, an exporter in Python walks the
fitted objects and writes a flat little-endian blob (format v1: magic `RPNE`, version, feature
count, spec version, components, CRC-32 checksum). The C++ engine parses and validates it.
The blob is a *derived* artifact: it can be regenerated from the bundle at any time, so it
needs no lifecycle, and rollback stays a pointer flip. `riskpulse models export-native` writes
it to a file only for the standalone C++ benchmark.

The parser treats the blob as untrusted input. Every length, index and dimension is checked
before use. Tree children must point forward, which also rules out cycles. Every categorical
node must test the one encoded input. A malformed blob raises `ValueError`; it never reads
out of bounds. Tests feed it truncated and bit-flipped blobs.

### 3. Numerics and the parity contract (fixed before measurement)
The reference is the Python path on the same float32 feature rows. Bit-for-bit equality is
expected only where both sides perform the same IEEE operations in the same order:

- **Tree raw scores: bit-exact.** Comparisons are on float64 values widened from float32,
  and the sum follows scikit-learn's order.
- **Dense layers: not bit-exact.** NumPy's float32 matrix product uses a BLAS whose summation
  order, blocking and FMA use are not specified. The engine accumulates in float32, in input
  order, with `-ffp-contract=off`, so it is reproducible across compilers. The two sides
  differ by a few float32 ulps. `exp`, `log` and `tanh` come from the platform's libm on both
  sides but are not guaranteed to be correctly rounded.

The contract, on every row of the validation window (never the test window) for each
supported family, the champion and the degraded model:

| Quantity | Tolerance |
|---|---|
| Model score before calibration (probability-valued) | \|Δ\| ≤ 1e-6 |
| Autoencoder error | relative \|Δ\| ≤ 1e-5 |
| Calibrated probability | \|Δp\| ≤ 1e-5 on at least 99.99 % of rows. A row above that must be explained by the calibrator alone: its score is within the score tolerance, and the reference calibrator applied to the native score reproduces the native probability to 1e-12. The difference is then the score's sub-1e-6 difference amplified by a steep part of the calibration map. Isotonic maps can be steep between adjacent blocks. Each such row is counted and reported, never hidden. |
| Decision (APPROVE / REVIEW / DECLINE) | identical, except rows whose reference probability lies within \|Δp\| of a threshold. Each is counted and reported |

The PLAN's exit criterion "within 1e-5" is this contract. A failure is a bug to fix, not a
tolerance to widen. Widening a tolerance needs a new ADR and a derivation, not a measurement.

### 4. Build and packaging
- A separate optional distribution, `riskpulse-native` (in `native/`): C++20, CMake ≥ 3.21,
  scikit-build-core, pybind11. The `riskpulse` package stays pure Python and never requires
  it; `uv sync --extra native` builds it.
- Flags: `-O3 -ffp-contract=off`, no `-ffast-math`. On Linux, libstdc++ is linked statically, so
  the slim runtime image needs no compiler runtime.
- The Python binding accepts only C-contiguous float32 `(n, n_features)` arrays. float64 is
  rejected rather than silently narrowed, because narrowing changes the inputs. It releases
  the GIL while computing. It runs on one thread, as serving does (ADR-0017).
- The core library has no Python dependency. A standalone C++ benchmark and a C++ test
  executable link it directly, and CI builds both with AddressSanitizer and
  UndefinedBehaviorSanitizer.

### 5. Engine selection in serving: verify, then trust
`RISKPULSE_SCORING__ENGINE` selects the engine: `auto` (default), `native` or `python`.

- `auto`: compile the bundle, then run a **load-time parity self-check**, the §3 tolerance on
  1,024 deterministic probe rows that cover known and unknown MCC codes and values far
  outside the training range. They contain no NaN: the feature contract has no missing
  values, and the Python reference rejects NaN for linear models. The engine's NaN paths
  (scikit-learn's missing-value routing in trees) are covered by the C++ tests.
  If anything fails (the extension is not installed, the family is unsupported, the blob is
  rejected, or the probe disagrees), serve with Python and log the reason.
- `native`: the same, but any failure stops startup. Use this where the speed is required
  rather than preferred.
- `python`: the reference path.

The engine in use, and the self-check's maximum difference, are exported per model role as
`riskpulse_scorer_engine_info{role, engine, model_id}` and
`riskpulse_scorer_native_parity_max_abs_diff{role}`. Thresholds and rules always come from the
bundle's decision policy, so a native and a Python scorer apply identical decision logic.

### 6. Benchmarks and targets (fixed before measurement)
All benchmarks are reproducible from the repository and write JSON to `benchmarks/results/`
with the host, compiler, flags, git SHA and model id.

| Level ([ADR-0014](0014-benchmark-taxonomy.md)) | What | Target |
|---|---|---|
| component, C++ only | `Engine::predict` on one row, standalone executable, no Python | p99 ≤ 50 µs (§11, re-scoped to inference) |
| component, from Python | `predict_proba` + `decide` on one row, native vs Python reference, same rows | reported; speed-up over the reference |
| component, batch | rows/s for batches of 1, 8, 32, 256 and 1,024, native vs Python | reported; the 256-row batch also against G5 (p95 ≤ 20 ms) |
| pipeline | `bench_scoring` (Redis round trip + features + model + decision) with the ensemble champion | §11: p50 ≤ 1 ms, p99 ≤ 5 ms. This closes OI-7, or the miss is reported |

Protocol: one thread. Rows are drawn with a fixed seed from the **validation** window and
cycled, so branch predictors do not see a single repeated row. There is a warm-up and at
least 20,000 single-row calls. p50, p90, p99, p99.9 and the maximum are reported. Each
configuration runs 3 times, and the spread is reported next to the median; a single best
run is never quoted.

## Consequences
- The Python path remains the executable specification. The engine is an optimisation that
  is checked against it on every load. It does not replace it.
- A new model family or a change to a supported one needs an exporter, an engine component
  and parity tests. Until then it is served by Python automatically.
- The exporter reads private scikit-learn attributes (`_predictors`, `_baseline_prediction`,
  `_bin_mapper`). The lock file pins scikit-learn. A version that changes them fails the
  parity tests in CI, and in serving it fails the load-time self-check, which falls back to
  Python under `auto`.
- Two implementations of each supported family must be kept in step. The contract in §3 and
  the probe-based self-check are what keep that safe.

## Results (2026-12-12, appended after measurement; the decisions above are unchanged)

Apple M3, 8 GB, macOS, Apple clang 21, `-O3 -ffp-contract=off`, one thread; the host was
swapping (3.6–3.75 of 4 GB swap in use) throughout. Bundles: the Phase 4 champion ensemble
`9651adeeb0893424` (hgb + mlp + autoencoder, stacker, isotonic), the degraded T0 HGB
`defd6a4073235e16` (Platt), and logreg `92aad1cc2712fd45`.

### Parity (§3), every validation row (557,877; `riskpulse models parity`)

| Bundle | Score max \|Δ\| | Probability max \|Δp\| | Rows over 1e-5 | Decision flips | Result |
|---|---:|---:|---|---|---|
| ensemble | 2.4e-7 | 5.2e-5 | 9 (0.0016 %), all explained by the isotonic step | 2, both rows within \|Δp\| of a threshold | pass |
| hgb (T0) | 0 (bit-exact) | 0 | 0 | 0 | pass |
| logreg | 1.8e-15 | 8.5e-13 | 0 | 0 | pass |

Per base in the ensemble: hgb 0 (bit-exact), mlp 1.9e-7, autoencoder relative 2.5e-6.
Reports: `reports/phase5/parity/`. The 9 rows sit on steep segments of the isotonic map,
where a score difference of ~1e-7 moves the probability by ~5e-5. That is the case the
contract's "explained by the calibrator" clause was written for before measurement.

### Latency (§6)

Component, median of 3 runs with the min–max spread, 20,000 single-row calls per run, 8,192
validation rows cycled
([`inference-20261212T001159Z.json`](../../benchmarks/results/inference-20261212T001159Z.json)):

| Single row, ensemble | p50 | p99 | p99.9 |
|---|---:|---:|---:|
| C++ standalone (`rp_bench`) | **11.0 µs** [10.9–11.0] | **13.6 µs** [13.6–17.3] | 15.2 µs |
| `Engine.predict` from Python | 11.7 µs | 14.5 µs | 15.9 µs |
| Native scorer, `decide(predict_proba(x), x)` | 14.6 µs | 17.3 µs | 18.0 µs |
| Python reference, same call | 1,527 µs | 1,633 µs | 1,857 µs |

- **§11 target (C++ p99 ≤ 50 µs): met**, 13.6 µs. The speed-up on the serving call is
  104× (p50). The binding adds ~0.7 µs, the Python decision policy ~3 µs.
- Batch throughput, ensemble: native ~110k rows/s from batch 32 up; Python 17k (batch 32),
  55k (256), 75k (1,024). The 256-row batch takes 2.3 ms native against 4.7 ms Python (G5
  limit: p95 ≤ 20 ms).
- Degraded HGB: 4.0 µs C++ p50 (Python 1,352 µs; 185×); ~220k rows/s.

Pipeline, `bench_scoring` with the ensemble champion and the Redis round trip, 3 runs
(`scoring-20261212T0014*`, `…0018*`, `…0021*`):

| One transaction | p50 | p99 | Model step p50 |
|---|---:|---:|---:|
| native (3 runs) | **0.386 ms** [0.375–0.406] | **1.29 ms** [1.22–1.32] | 21 µs |
| python, same session | 2.83 ms | 5.97 ms | 2,012 µs |

**§11 target (p50 ≤ 1 ms, p99 ≤ 5 ms): met in every run. OI-7 is closed** for the in-process
path. Redis and feature assembly (p50 ~365 µs) are now 95 % of the call. The end-to-end
stream benchmark with the ensemble is still owed (OI-1).

### One optimisation, measured before and after

The first measurement
([`inference-20261211T235931Z.json`](../../benchmarks/results/inference-20261211T235931Z.json))
met the targets (C++ p99 22.5 µs). It also showed that native batch throughput was flat at
~58k rows/s, *below* Python's 74k at batch 1,024, which vectorises across rows. A profile
of `rp_bench` put 90 % of the time in tree traversal (mlp 7 %, autoencoder 2 %): walks are
chains of dependent loads. Two changes, neither of which touches arithmetic:

1. **24-byte nodes** (was 40): a leaf's value and a split's threshold share one field, and
   the flags live in the low bits of the bitset index.
2. **Lockstep walks** of 8 independent (tree, row) pairs, so their loads overlap. Blocks of
   32 rows go tree by tree, with rows in the lanes. A single row walks 8 consecutive trees at
   once. Leaf values are still added to each row's sum in tree order.

Each row's floating-point operations are the same, in the same order. That held: outputs of
the old and new builds are **bitwise identical** on all 557,877 validation rows for all
three bundles (predict, base scores, and single-row calls). A C++ test checks block versus
single-row evaluation against an in-order reference walk, across lane and block
boundaries.

| C++ standalone | Before | After |
|---|---:|---:|
| ensemble, single-row p50 / p99 | 16.8 / 22.5 µs | 11.0 / 13.6 µs |
| ensemble, batch 1,024 | 58.8k rows/s | 110.8k rows/s |
| degraded HGB, single-row p50 | 3.5 µs | **4.0 µs (slower)** |
| degraded HGB, batch 1,024 | 264k rows/s | **221k rows/s (slower)** |

The degraded model's trees are small enough to stay in cache. For it the lane bookkeeping
costs more than the overlapped loads save. Both of its numbers stay two orders of magnitude
inside every target, and it serves only while Redis is down. A second code path chosen per
model was judged not worth its complexity. The regression is recorded here instead.
