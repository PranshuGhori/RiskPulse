# ADR-0011: Evaluation metrics and uncertainty

- **Status:** accepted (Phase 2)
- **Date:** 2026-12-11

## Context
At 0.2 % prevalence, accuracy and ROC-AUC say little: a model can have ROC-AUC 0.97 and
still flood analysts. The brief asks for PR-AUC, fraud recall, FPR, latency and
throughput. Each needs a precise definition, or results are not comparable across phases.

## Decision
- **PR-AUC = average precision**: step-wise, not interpolated (trapezoidal PR-AUC is
  optimistic). It is tie-aware: tied scores are one threshold. It is checked against
  scikit-learn's `average_precision_score` by a property test, with and without weights
  and ties.
- **Two FPR-based metrics, never conflated:**
  - `recall_at_fpr(t)`: the best recall with FPR <= t, with the threshold chosen on the
    evaluated data. This measures ranking quality and is reported with CIs.
  - **Operating point**: the threshold is fixed on *validation* for a target FPR, then
    applied to test. The report shows the *realised* FPR, recall, precision, alert rate
    per 10 k transactions and amount-weighted recall. This is what a deployment
    experiences.
- **Targets**: FPR 0.1 % and 1 % (operating points), and also 0.5 % for ranking.
- **Calibration**: adaptive-bin (equal-mass) ECE, Brier, log loss, and calibration in the
  large (expected against observed positives). Equal-width bins put about 99 % of rows
  in one bin at this prevalence.
- **Per-fraud-type recall** at the 1 % operating point, using simulator ground truth.
  Aggregates hide that a model can miss one scenario entirely (mimicry).
- **Uncertainty**: a Poisson(1) bootstrap over **cards** (200 replicates, percentile 95 % CI).
  Transactions of one fraud incident are correlated, so a row bootstrap understates
  variance. A test shows the cluster CI is wider than the row CI on clustered data. The
  curve is sorted once, and each replicate costs only two weighted cumulative sums.
- **Champion selection** uses raw-score validation PR-AUC. Calibrated validation scores
  are in-sample for the calibrator, and isotonic would reward its own overfit. The raw
  test PR-AUC is reported alongside the calibrated one, so the cost of isotonic ties is
  visible.

## Alternatives considered
- **Cost-based metric (expected $ loss).** Business-relevant, but it needs cost
  assumptions per alert and per missed fraud. Amount-weighted recall is reported as a
  proxy now; a configurable cost model belongs to Phase 5 decisioning.
- **DeLong CIs for ROC-AUC.** They do not handle clustered data. The bootstrap covers
  every metric uniformly.

## Consequences
- Every number in a report has a definition here and a test in `tests/unit/ml/test_metrics.py`.
- With about 2 k test positives, the CIs are roughly ±0.05 PR-AUC. Differences between
  the top models (HGB, RF, LR) are within that range on the simulator. The report says so
  instead of declaring a winner by the third decimal.

## Observed after the first run (2026-12-11)
The pre-registered champion rule (best raw validation PR-AUC) chose logistic regression
(0.651) over random forest (0.647) and HGB (0.644). On test, LR is the weakest of the three
at the 0.1 % operating point (recall 0.778 [0.743, 0.809] against HGB 0.838 [0.809, 0.858]).
The rule was applied as written and the report shows its outcome. **Decision for Phase 4
onwards:** promotion compares candidates on validation *recall at the decline-FPR operating
point*, with a paired card-level bootstrap, and requires a significant improvement to replace
the incumbent. This change was made after seeing test results. It is recorded here so that
it is not mistaken for a pre-registered choice, and it will be judged on later datasets
(drift scenario, external data), not on this test set.
