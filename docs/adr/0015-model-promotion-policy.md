# ADR-0015: Model promotion policy (pre-registered)

- **Status:** accepted
- **Date:** 2026-12-11. Written at the start of Phase 3, **before** any model was trained or
  evaluated under the Phase 3 feature spec, and before any of the future test sets listed
  below was opened.
- **Supersedes:** the champion rule in [ADR-0011](0011-evaluation-methodology.md) ("best raw
  validation PR-AUC") for every decision made from now on.

## Context
Phase 2 showed that the original rule (best raw validation PR-AUC) picks between models that
are statistically indistinguishable. It chose logistic regression, which is the weakest of
the top three at the decline operating point on test. Changing the rule *after* seeing test
results is exactly the test-driven selection a holdout is meant to prevent. The fix is to fix
the rule in writing first, apply it to data nobody has looked at, and keep a record of every
time a test set is opened.

## Decision

### 1. Data roles
| Data | May be used for | Must never be used for |
|---|---|---|
| Training window | Fitting models | — |
| Validation window (labels as of the cutoff) | Hyper-parameter choice, calibrator choice and fit, thresholds, **promotion decisions** | — |
| Test window / sealed set | Reporting the frozen decision | Any choice: model, hyper-parameters, calibration, thresholds, features, this policy |

A test set is **burned** once any metric on it has been seen. A burned set stays useful for
reporting and regression checks, but evidence from it cannot justify a change. Burned so far:
the Phase 2 simulator test window (`default` seed, days 42–55) and the ULB time split.

**Sealed future test sets** (not yet opened): the `drift` simulator scenario, a fresh-seed
`default` dataset (seed chosen when it is generated, recorded in its manifest), TabFormer, and
IEEE-CIS. Each is opened only to evaluate bundles that were already selected and registered.

### 2. What is compared
The deployed function: the model's score passed through its calibrator, as the scorer serves
it. On validation, calibrated scores come from the same 2-fold temporal cross-fit used to
choose the calibrator ([ADR-0012](0012-probability-calibration.md)), so they are out of
sample for the calibrator. Labels are `y_asof`, the labels known at the cutoff, as an
operator would have them.

Eligible champion families: supervised models on the full spec (today `logreg`,
`random_forest`, `hgb`; Phase 4 adds the TF models). Rules, prior, amount-only and isolation
forest are reporting baselines. Tier ablations (`hgb_t0`, `hgb_t0_t1`) are not champions; the
**degraded-mode model** (used when Redis is down, ARCHITECTURE §10) is chosen by the same
procedure among T0-only candidates.

### 3. Statistics
- **Primary metric:** recall at FPR 0.1 % (the decline operating point).
- **Paired card-cluster bootstrap:** 500 replicates, seed 20261211, Poisson(1) weights per
  card shared by all candidates in a replicate. Δ(A, B) = metric(A) − metric(B) per replicate.
  "Significantly better" means the 5th percentile of Δ is above 0. "Not significantly worse"
  means the 95th percentile of Δ is at or above 0.

### 4. First selection (no incumbent, or the incumbent's feature spec no longer matches)
1. Rank eligible candidates by the primary metric's point estimate.
2. Keep the set S of candidates **not significantly worse** than the leader.
3. Pick the member of S that comes first in the fixed cost order `logreg`, `hgb`,
   `random_forest` (fastest to slowest batch inference, measured in Phase 2). Phase 4 appends
   its models to the end of this order.
4. It must pass the serving gate (§6).

Preferring the cheapest model among ties is deliberate. It is the rule a production team
applies, and it removes the temptation to break ties by looking at test.

### 5. Challenger against an incumbent
A challenger replaces the champion only if **all** of these hold on the same validation window:

| Gate | Condition |
|---|---|
| G1 Improvement | Δ recall at FPR 0.1 % ≥ +0.01 (point) **and** its 5th percentile > 0 |
| G2 Non-inferiority, review band | 5th percentile of Δ recall at FPR 1 % ≥ −0.02 |
| G3 Non-inferiority, ranking | 5th percentile of Δ PR-AUC ≥ −0.02 |
| G4 Calibration | cross-fitted log loss ≤ 1.05 × the incumbent's |
| G5 Serving | the serving gate (§6) |

Every gate's value is written to the decision record, pass or fail.

### 6. Serving gate
- The bundle's `feature_spec_version` equals the serving spec (enforced again on load).
- Scoring a 256-row batch with one inference thread takes p95 ≤ 20 ms on the reference host
  (100 repetitions after warm-up). p95, not p99: with 100 repetitions p99 is the second-worst
  call, which on a shared, swapping laptop measures page faults rather than the model. (This
  definition was tightened from "p99 of 50" while testing the code on a synthetic fixture,
  before the policy was applied to any real data.) This bounds the scorer's micro-batch cost (Phase 3 measures
  the end-to-end path).
- From Phase 3: the online/offline parity tests pass for the spec.

### 7. Process
- Selection runs **before** any test metric is computed. The code computes and writes the
  decision record first, then evaluates test. A report shows the decision record next to
  the test results, with timestamps.
- Every evaluation of a test or sealed set is appended to `reports/evaluation_ledger.jsonl`:
  dataset fingerprint, window, bundles evaluated, policy version, and whether the set was
  already burned. The ledger is committed with the reports, so re-opening a set is visible.
- The policy constants live in `riskpulse.ml.promotion.POLICY` and are hashed into
  `POLICY_VERSION`, which every decision record carries. Changing the policy means a new ADR,
  a new version, and applying it only to sets that are still sealed.

## Consequences
- With about 1,000 validation positives, many comparisons will be ties, and the cheapest tied
  model wins. Gains that appear only on test are not gains.
- The policy does not cover online signals (shadow traffic, matured live labels). Phase 6
  adds a shadow period, judged on labels that mature after the promotion decision.
- The Phase 2 champion (logreg, chosen under the old rule) keeps its record. The Phase 3 spec
  change invalidates it, so the first Phase 3 champion is chosen under §4.

## Alternatives considered
- *Keep "best validation PR-AUC":* rewards noise; PR-AUC also weighs regions of the curve the
  business never operates in.
- *Select on a combined train+validation cross-validation:* temporal CV with immature labels
  near the cutoff is biased in ways that are hard to audit; a single forward validation
  window matches deployment.
- *Multiple-comparison correction across all candidates:* more principled for many
  candidates. With three eligible families, the cost-ordered tie rule is simpler and
  conservative in the direction that matters (it favours the cheaper incumbent-like choice).
