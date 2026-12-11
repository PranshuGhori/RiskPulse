# ADR-0018: Deep models, stacked ensemble and decision rules (pre-registered)

- **Status:** accepted
- **Date:** 2026-12-11. Written at the start of Phase 4, **before** any TensorFlow model was
  trained on a simulator dataset (only on synthetic unit-test fixtures). Every choice below is
  fixed before validation or test results for these models exist.
- **Extends:** [ADR-0015](0015-model-promotion-policy.md), as its §4 step 3 anticipated
  ("Phase 4 appends its models to the end of this order").

## Context
Phase 4 adds the TensorFlow models from ARCHITECTURE §5: a deep tabular classifier, an
autoencoder trained on legitimate traffic only, and a stacker that combines them with
gradient boosting. Three risks shape the design:

1. **Selection on the data used to fit the stacker.** The stacker is fit on the validation
   window (ARCHITECTURE §5), and the promotion policy also decides on the validation window.
   Judged naively, the stacker would be scored on the rows it was fit on.
2. **Tuning a novelty detector on known fraud.** If the autoencoder's configuration is chosen
   by labelled PR-AUC, it becomes a weaker supervised detector of the fraud types already
   labelled, which defeats its purpose.
3. **TensorFlow on the hot path.** Keras `predict` costs milliseconds per call in overhead
   alone (ARCHITECTURE §5), and pickling Keras objects into the registry is fragile.

## Decision

### 1. Models
| Family | Inputs | Architecture and training | Role |
|---|---|---|---|
| `mlp` | 33 numeric spec features (standardised) + MCC embedding (dim 8) | Dense 128 → 64, ReLU, dropout 0.1, one logit. Adam 1e-3, batch 2,048, at most 40 epochs | Champion candidate |
| `autoencoder` | the 33 numeric features (standardised) | 33 → 32 → 8 → 32 → 33, ReLU hidden layers, linear output, MSE. Same optimiser and epoch limit | Novelty score; stacker input; reporting baseline |
| `ensemble` | the full spec, through its base models | Logistic regression over z = [logit(hgb), logit(mlp), log(AE error)], standardised | Champion candidate |

- **Preprocessing** is NumPy, identical in training and serving. Numeric features are
  standardised with the training window's (sample-weighted) mean and standard deviation and
  clipped to ±8. MCC codes with at least 50 training rows get their own embedding row. All
  other codes share row 0, as unknown codes do in serving. This matches logreg's
  `min_frequency=50`.
- **Early stopping** uses the last 15 % of the training window by event time (patience 4,
  best weights restored). The validation window stays reserved for selection. The networks
  therefore fit on 85 % of the training rows that the other families use. This is a stated
  handicap, not tuned away.
- **`mlp` grid**, chosen within the family by raw validation PR-AUC (the rule every family
  follows, ADR-0011):
  1. weighted binary cross-entropy;
  2. weighted binary cross-entropy with positives up-weighted ×5;
  3. weighted focal loss, γ = 2.

  The weights are the inverse sampling weights of the negative down-sampling (ADR-0010).
- **`autoencoder`** has one fixed configuration with **no label-based tuning**. It trains on
  training rows whose as-of label is 0. These still contain unreported fraud, as real
  "legitimate" traffic does. Its score is the mean squared reconstruction error.
- **Determinism:** seeded with `keras.utils.set_random_seed`, op determinism on, and a fixed
  number of intra-op threads. The same seed and data give the same weights (tested).
- **Not built: a hashed-merchant embedding** (ARCHITECTURE §5 mentions one). The merchant id
  is not a spec feature. Adding it means spec v3, the online path and the parity tests.
  Merchant risk already enters through `merchant_log_count_1h` and `merchant_cb_rate_30d`.

### 2. Serving without TensorFlow
TF only trains. The trained weights are copied into small NumPy inference objects (float32
matrix products) that the registry bundle stores. A bundle with a deep model therefore
loads and scores without TensorFlow installed: the scorer image and the scoring worker stay
TF-free.
- A parity test checks the NumPy forward pass against Keras on the same inputs, to within
  1e-5 absolute on probabilities and 1e-4 relative on reconstruction errors.
- These weights are what the Phase 5 C++ engine consumes. The SavedModel export for SageMaker
  moves to Phase 7, where it is used.

### 3. Stacker without self-evaluation
- **Deployed stacker:** fit on the whole validation window (as-of labels). Its calibrator is
  then chosen by the usual temporal cross-fit (ADR-0012).
- **Promotion comparison** ([ADR-0015](0015-model-promotion-policy.md) §2) uses out-of-fold
  scores for the stacker as well as the calibrator. The validation window is split into the
  same two temporal halves. On each half, the stacker and the calibrator are fit, and the
  other half is predicted. So the ensemble is never judged on rows that shaped its weights,
  exactly as single models are never judged on rows that shaped their calibrators.
- **The base models are fixed in advance:** the selected `hgb`, the selected `mlp` and the
  `autoencoder`. There is no search over base subsets. The report lists the stacker
  coefficients.
- **The stacker's "valid PR-AUC"** in the report is the out-of-fold value, labelled as such.

### 4. Promotion
- `POLICY.eligible` becomes `logreg, hgb, random_forest, mlp, ensemble`, in that order. The
  Phase 4 families are appended at the end, regardless of their measured cost, as ADR-0015
  fixed. The statistics, gates, seeds and serving gate are unchanged.
- `POLICY_VERSION` becomes `2-<hash>`. Decision records made under version 1 stay valid for
  the decisions they recorded.
- The registered Phase 3 champion (logreg, spec v2) is the **incumbent**. The cheapest
  candidate not significantly worse than the leader becomes the challenger (§4), and it must
  pass gates G1–G5 (§5) to replace the incumbent.
- The degraded-mode model is unchanged: `hgb_t0`, chosen by the same procedure in Phase 3.
  The Phase 4 plan item "degraded-mode model" was delivered there.

### 5. Decision rules (escalation only)
- A rule can raise APPROVE to REVIEW. It never declines, and it never lowers a model decision.
  There is one rule, from ARCHITECTURE §5: implied travel speed above 1,000 km/h
  (`log_speed_kmh > log1p(1000)`).
- **Budget:** the review threshold is chosen jointly on validation, so that the FPR of
  (score > threshold, or a rule fires) is at most 1 %. Rules spend part of the review budget;
  they do not add to it. The decline threshold is unaffected.
- **Enablement criterion, fixed now:** the rule ships only if, on validation, the joint
  policy's recall at the 1 % review budget is at least the model-only recall at the same
  budget. Otherwise the bundle ships with no rules, and the report says so.
- **Degraded mode:** rules are not applied. The speed feature is T1, which is unavailable
  when Redis is down.
- Rules belong to the bundle's decision policy next to the thresholds, because the joint
  threshold depends on the model's score distribution.

### 6. Novelty ablation (reporting only)
For each fraud type (`card_testing`, `account_takeover`, `stolen_card_pos`, `fraud_ring`,
`mimicry`; `friendly_fraud` is label noise, not an attack):
1. Drop that type's rows from the training and validation windows.
2. Retrain `hgb`, `mlp` and `autoencoder` with the selected configurations.
3. Refit two stackers, with and without the autoencoder, and their calibrators and thresholds.
4. Report recall on the held-out type in the test window at the validation-fixed 1 % review
   threshold, for each model and both stackers.

The test window is already burned (ADR-0015), so this ablation is reporting only and decides
nothing. Each opening is written to the evaluation ledger.

### 7. Exit criteria (from PLAN.md, made precise)
- **Ensemble against the best single model:** compare PR-AUC on validation, out of fold,
  with the paired bootstrap. Also report the burned test window. If the ensemble does not
  win, the report says why, using the coefficients, the bootstrap intervals and per-type recall.
- **Metric targets** (ARCHITECTURE §11): reported for the deployed champion, met or
  explained.

## Consequences
- With about 1,000 validation positives and a strong incumbent, the most likely promotion
  outcome is "incumbent kept". That outcome is acceptable. Gains must show up out of fold on
  validation, not on test.
- A future base-model change retrains the stacker. The ensemble bundle pins its bases, so a
  partial update is impossible by construction.
- The serving cost of the ensemble is the sum of its bases, about the cost of HGB. The
  serving gate measures it.

## Alternatives considered
- *Fit the stacker on out-of-fold training predictions (K-fold over the training window):*
  avoids the validation coupling, but costs K extra trainings of every base model, including
  the networks. On an 8 GB laptop that is a poor trade when cross-fitting on validation gives
  an honest comparison for the price of two tiny logistic regressions.
- *A fixed average of base logits (no fitted weights):* simpler, but the base scores are on
  incomparable scales (the autoencoder especially), and the plan calls for a fitted stacker.
- *Serve through TF (SavedModel or TFLite):* adds a large runtime to the scorer image and
  milliseconds of overhead per call, for two small dense networks.
- *Tune the autoencoder on validation PR-AUC:* rejected for the reason in Context, item 2.

## Results (2026-12-11, appended after the run; the decisions above are unchanged)

Run: `make models` ([report](../../reports/phase4/simulator/REPORT.md)), policy `2-c6f3f8672e`, 6 minutes,
peak RSS 2.6 GB. Validation figures are out of fold. Test figures come from the burned
window and are reporting only.

**Selection.** The grid picked `mlp` with BCE and positives ×5 (validation PR-AUC 0.651; plain BCE 0.647; focal 0.644).
Every network stopped early, between epochs 16 and 24. The stacker weights per standard
deviation are mlp +2.27, autoencoder +0.39 and hgb +0.31.

**Promotion.** The ensemble led on recall at FPR 0.1 % (0.882). Every other candidate was
significantly worse, so it became the challenger, and it passed all five gates against the
logreg incumbent:

| Gate | Value | Pass |
|---|---|:-:|
| G1, Δ recall at FPR 0.1 % | +0.084, p05 +0.050 | ✅ |
| G2, Δ recall at FPR 1 % | +0.041, p05 +0.024 | ✅ |
| G3, Δ PR-AUC | +0.031, p05 +0.005 | ✅ |
| G4, log-loss ratio | 0.80 | ✅ |
| G5, 256-row batch p95 | 4.4 ms | ✅ |

The degraded model stays `hgb_t0`. Exit criterion: the ensemble is significantly better than
the best single model by validation PR-AUC (logreg): Δ +0.031 [p05 +0.005]. On the burned
test window the ensemble's PR-AUC is 0.685 [0.631, 0.731], against mlp 0.675, hgb 0.646 and
logreg 0.616. Against ground truth it is 0.945.

**Rules.** The impossible-travel rule shipped for hgb, mlp, random forest and the
autoencoder. It did **not** ship for the champion ensemble or for logreg. With isotonic
calibration, the joint review threshold falls on a tied score level, which leaves the joint
policy at 0.71 % FPR, under budget, and its recall below model-only recall (0.929 against
0.933). The criterion therefore rejected the rule, as designed. On validation the rule
catches one positive that the ensemble misses.

**Findings that were not anticipated.**
1. **The autoencoder's threshold does not hold over time.** Its 1 % validation threshold gives
   28–37 % FPR on legitimate test traffic. The cause is `card_age_days` ("days since the card
   was first seen"). A dataset that starts on day 0 bounds that feature, so it drifts upward
   by construction: its share of the reconstruction error is 0.53 on train, 2.97 on
   validation and 14.3 on test. The drift is visible from train to validation, so the fix
   does not rest on test evidence. It is recorded as open issue OI-6.
2. **The ensemble overshoots the review budget on test:** 1.18 % FPR at a 1 % target. Every
   single model stays under (0.43–0.78 %), and so does the ensemble without the autoencoder
   (0.35–0.44 % in the ablation). The autoencoder input carries the drift into the
   ensemble. The decline threshold holds: 0.073 % at a 0.1 % target, recall 0.843.
   Within validation the ensemble's thresholds were stable (0.96 % realised in the later
   half), so a validation-only check would not have caught this. The policy does not test
   threshold stability across a gap. Under ADR-0015 this evidence comes from a burned set,
   so it does not reverse the promotion. It feeds a future gate (OI-6), applied only to
   sealed sets.
3. **Novelty.** The pre-registered view (recall at the validation threshold) credited the
   autoencoder with recall it bought with false positives. An FPR-matched view (1 % on
   legitimate test rows) was added for reporting. In that view, the autoencoder alone
   catches held-out card testing (0.98) and stolen-card fraud (0.40), where the supervised
   models catch 0.01–0.05. The stacker, fit only on attack types it has seen,
   underweights the autoencoder: the ensemble gains only modestly over its no-autoencoder
   version (0.40 against 0.28, and 0.063 against 0.027). Held-out mimicry defeats every
   model. A separate novelty alert channel with its own budget would use this signal
   better, but only once OI-6 makes the autoencoder's threshold stable.
4. **Latency.** With the ensemble as champion, in-process scoring of one transaction
   including Redis takes p50 2.25 ms and p99 3.66 ms. The §11 target is p50 ≤ 1 ms; logreg
   met it at 0.95 ms. Most of the model time is scikit-learn's per-call overhead on single
   rows. The serving gate measures only 256-row batches. This is recorded as open issue
   OI-7, for the Phase 5 native engine. The promotion stands: per the owner's direction,
   performance targets do not override a measured quality gain, and a missed target is
   reported as missed.
