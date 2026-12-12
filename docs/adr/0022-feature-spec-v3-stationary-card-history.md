# ADR-0022: Feature spec v3, with no features that grow with observation time

- **Status:** accepted
- **Date:** 2026-12-11 (Phase 6). Fixed before the fresh-holdout run
  ([ADR-0024](0024-fresh-holdout-evaluation-under-policy-v3.md)), from unburned data only.
- **Amends:** [ADR-0009](0009-feature-semantics-and-point-in-time-correctness.md) and the
  spec v2 table in [ADR-0016](0016-online-feature-path.md). Spec version `2-35179eb398` →
  **`3-7939b9d7da`**, 34 → **32** features (T0 8, T1 18, T2 6).
- **Closes:** OI-6 step (1) in [PLAN.md](../PLAN.md).

## Context
OI-6 found that the simulator's population is closed: there is no card issuance and no
churn, only device churn. Any feature measured "since the card was first seen" therefore
measures time since **observation** began, not anything about the card. The autoencoder's
reconstruction error drifted on `card_age_days` across the Phase 4 test window, and that
drove the ensemble's realised review FPR to 1.18 % against a 1 % budget.

That finding came from a burned window. The decision here rests on data that was never used
for testing. The evidence comes from [ADR-0021](0021-drift-detection-and-alerting.md)'s
tooling, run on the spec-v2 default backfill:

- **Days read:** 0–41 only. Days 42–55 are the burned test window.
- **Reference:** the validation window (days 28–34).
- **Reproducible with:** `uv run python scripts/drift_spec_v2_evidence.py
  data/features/default reports/phase6/drift/spec-v2-default-days0-41.json`.

Weekly PSI against days 28–34, for every non-calendar feature whose PSI exceeds 0.02 in any
week:

| feature | days 7–13 | 14–20 | 21–27 | 35–41 | after warm-up |
|---|---|---|---|---|---|
| `card_age_days` | 8.28 | 8.28 | 8.28 | **5.36** | never stationary |
| `card_log_txn_count` | 2.62 | 0.77 | 0.14 | **0.087**, rising (0.16 on day 41) | never stationary |
| `merchant_cb_rate_30d` | 0.74 | 0.19 | 0.03 | 0.002 | stationary from about day 24 |
| `card_log_devices` | 0.22 | 0.05 | 0.008 | 0.005 | stationary from about day 14 |
| `log_km_from_centroid` | 0.06 | 0.02 | 0.004 | 0.002 | stationary |
| `is_new_device` | 0.03 | 0.006 | 0.001 | 0.000 | stationary |
| `is_new_merchant` | 0.03 | 0.005 | 0.001 | 0.000 | stationary |

The two kinds of behaviour need different remedies:

- **Unbounded drift.** `card_age_days` grows by one per day for every card. `card_log_txn_count`
  grows with the log of activity. Their distributions after the reference window were never
  seen in training, and a later or longer training window only moves the problem. A
  deployed model meets this from the first day after training.
- **Warm-up drift.** Windows of up to 30 days fill up, and label-dependent features also wait
  for the label delay. The drift ends once the longest window has filled, and a real
  deployment's feature store has the same cold start. The remedy is a burn-in at least as
  long as the longest window before training data starts. That concerns the data layout,
  not the spec, and is tracked as OI-10.

## Decision
1. **Remove `card_age_days` and `card_log_txn_count`** from T1. There is no replacement in
   v3.
2. **Keep every warm-up-drift feature.** They are stationary once their windows have filled,
   and they carry signal that a production system would also have: merchant chargeback
   rate, new device, travel distance.
3. **Keep `is_first_card_txn`.** It is bounded and decays to a constant. It is 1 on 0.29 % of
   rows in days 7–13 and on 0.006 % in days 35–41. It also determines the defaults of the
   other T1 features on a card's first transaction, so removing it would change their
   semantics.
4. **The change is transform-only.** `_Card` and the Redis Lua state are unchanged. Only
   `t1_features` stops emitting the two values. `n` is still needed by `amount_zscore`, the
   centroid and `is_first_card_txn`. `first_ts` is now carried but read by no v3 feature.
   It stays: dropping it would change the Lua state layout and the T1 snapshot for no gain
   in correctness, and a later spec could use it for a capped newness feature if a
   population model with issuance made one meaningful. Online
   and offline still share the one transform, so the bit-for-bit parity contract (ADR-0016)
   needs no new test. The existing parity tests run unchanged on v3. Because the Redis key
   namespace is the spec version, a v3 scorer never reads v2 state.
5. **Spec mismatches are refused.** `load_split` refuses a backfill built under another
   spec, and the scorer refuses a reference profile from another spec (ADR-0021).

### Candidates measured and rejected
Capped versions were measured as replacements. They are stationary after warm-up (weekly
PSI ≤ 0.01 from day 21) but are not adopted:

| candidate | days 7–13 | 14–20 | 21–27 | 35–41 |
|---|---|---|---|---|
| `log1p(min(n, 5))` | 0.15 | 0.02 | 0.003 | 0.001 |
| `log1p(min(n, 10))` | 0.47 | 0.08 | 0.010 | 0.004 |
| `min(age_days, 7)` | 0.64 | 0.007 | 0.000 | 0.000 |
| `age_days < 1` | 0.012 | 0.001 | 0.000 | 0.000 |

In a closed population, all of their variation is warm-up. In days 7–13, 20 % of rows have
fewer than 10 prior transactions, against 1 % in days 35–41. A model would learn from
training rows a relationship that has nearly no support later, which is the same
train/serve mismatch in a smaller form. A real deployment with card issuance would want a
stationary newness signal. The right source for that is the issuer's account-open date,
which the closed simulator population does not model (no issuance or churn; see Context).

## Consequences
- Every bundle and backfill from spec v2 is incompatible with v3 code. That includes the
  Phase 2–5 registry, `data/features/default` and the demo registry. Re-run `make backfill`
  and `make baselines`. Phase 2–5 results stay valid as v2 results: they were recorded with
  their spec version and are not re-labelled.
- `make demo` trains its own registry from scratch, so it needs no migration.
- The T1 state and the Lua script are unchanged, and C++ inference reads feature indices
  from the blob, so neither needed a code change.
- Removing two of 34 features may cost discrimination in this simulator, where card age
  partly proxies for warm-up rows. That is wanted: whatever it measured was not a property
  of the card. The fresh-holdout run (ADR-0024) reports v3 results without a v2 comparison
  on the same data, because training v2 on that data would be a second look at its test
  window.
