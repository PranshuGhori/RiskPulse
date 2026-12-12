# ADR-0024: Fresh-holdout evaluation under policy v3 (pre-registration)

- **Status:** accepted
- **Date:** 2026-12-11 (Phase 6). Written before the dataset below was generated. A SHA-256
  of this file up to the results line was recorded before generation, and the results
  section repeats it so the protocol can be checked as unedited. Results are appended below
  the line and never edited into the sections above it.
- **Applies:** [ADR-0020](0020-promotion-policy-v3-latency-and-threshold-stability.md)
  (policy v3, `3-3657b0aef2`) with feature spec v3
  ([ADR-0022](0022-feature-spec-v3-stationary-card-history.md), `3-7939b9d7da`). This is
  the run ADR-0020 §4 reserved v3 for: OI-6 step 3.

## Why pre-register
The default dataset's test window (days 42–55) has been opened by Phases 2–5, and its
results shaped G6, G7 and spec v3. Evaluating those decisions on that window would grade
them on the data that motivated them. So the evaluation runs on a dataset that does not
exist yet. Everything that could be tuned is fixed here first: the data, the features, the
candidates, the gates and what gets reported.

## Protocol
1. **Data.** Generate [`configs/simulator/fresh-v3.yaml`](../../configs/simulator/fresh-v3.yaml)
   once: seed **20261212**, 77 days, from 2026-01-05. Population and behaviour are the
   `default` dataset's, and only the name, seed and length differ (checked). The manifest's
   fingerprint is recorded below.
2. **Features.**
   - Backfill with the reference engine (`riskpulse features backfill`).
   - Backfill again with Spark (`riskpulse features backfill-spark --check-against`). The two
     must be identical on every row and column. If they are not, stop: Spark is fixed before
     any training. Training reads the reference output either way.
3. **Drift, before the test window.**
   - Run `riskpulse monitor drift` on days 7–62, by week. The reference is the validation
     window (35–42). The test window (63–77) is not read.
   - This step is descriptive. Nothing below changes because of what it shows.
4. **Training and decision.** One command, with the repository's defaults for everything
   else (negative sampling 0.2, 200 bootstrap replicates, seed 0, ablations and the novelty
   ablation on):

   ```
   riskpulse train baselines data/features/fresh-v3 --policy 3 --deep \
       --registry models/fresh-v3/registry --report-dir reports/phase6/fresh-v3
   ```

   - **Split:** the layout is `TemporalSplit.policy_v3()`: train 7–35, validation 35–42,
     stability 49–56, label cutoff 63, test 63–77.
   - **Candidates:** the full Phase 4 zoo, the TensorFlow models and the stacked ensemble.
     The promotion order and eligibility are policy v3's.
   - **Separate registry:** the run uses its own registry, so the development registry's v2
     champion is not touched.
   - **Ledger:** the opening is logged in `reports/evaluation_ledger.jsonl`.
   - **Machine:** the run happens with no other RiskPulse workload and no Spark job running,
     because G6 times single-row latency on this machine.
5. **One opening.** If the run fails before the test window is opened, it may be fixed and
   rerun; the ledger shows whether it was opened. If a defect is found after opening, the
   fix is documented and the rerun is logged as a second opening (`already_burned: true`).
   Both results are reported.

## What will be reported, whatever it shows
- The decision: the champion, or "no promotion", with every candidate's G1–G7.
  - Under G6: p50 and p99, and the engine used.
  - Under G7: the review-threshold FPR on validation and on the stability window, their
    ratio, and the number of legitimate rows.
- Test-window metrics for every model:
  - PR-AUC with confidence intervals;
  - the **realised FPR at the review (1 %) and decline (0.1 %) operating points** against
    their budgets;
  - recall at those points.
- **Did G7 predict test behaviour?** The stability-window FPR ratio is compared with the
  realised test-window FPR ratio for the champion and for every candidate. G7 was introduced
  to catch the Phase 4 overrun (1.18 % against 1 %). This is its first out-of-sample
  check.
- The drift report on the test window, computed after the single opening as a description.
  It says whether inputs moved between validation and test.
- The Spark parity result and both backfill times (ADR-0023).

## What this cannot show
- **One seed of one simulator.** The result is evidence about this pipeline on this
  generative process, not an estimate for any real portfolio.
- **No v2 comparison on the same data.** Training spec v2 or policy v2 on the fresh test
  window would be a second look at it, and comparing to that would invite choosing between
  them on test results.
- **The warm-up exposure stays in.** The v3 layout starts training on day 7, so it includes
  the 30-day merchant-window warm-up (OI-10, ADR-0022). That is part of the pre-registered
  layout and is left in place. The training-window drift report shows its size.

---

## Results

*(Appended 2026-12-12, after the run. The sections above are not edited.)*

### Protocol integrity
- **Pre-registration:** the SHA-256 of this file up to the line above,
  `3d709b32ab2687552815e1e768eaa44d0a051bfc48888ed1ad8b1b5e11064e40`, was recorded at
  02:12:53Z (`reports/phase6/preregistration-0024.sha256`) and recomputed after the run:
  unchanged.
- **Dataset:** generated once at 02:21:57Z. 6,114,697 transactions, fraud rate 0.24 %,
  fingerprint `af7d6df30c662c5bf0bb692c21501e8bc0b8c509fdba46692d5fed451f922fba`.
- **Ledger:** one opening, at 02:42:37Z, `already_burned: false`, policy `3-3657b0aef2`,
  spec `3-7939b9d7da`.
- **Runtime:** the run took 387.8 s. No other workload or container was running.

### Step 2: features
- **Reference backfill:** 228.2 s.
- **Spark backfill:** identical on all 6,114,697 rows and every column, bit for bit
  (`reports/phase6/spark/fresh-v3-parity.json`).
- **The first Spark attempt** finished and published its output. Its parity check was then
  killed at the container's 3 GB limit, because the comparison loaded both files whole. That
  was a defect in the comparison tool. It was fixed to stream day by day, then tested
  against a one-ulp change, and the whole job was rerun within the same limit. Training read
  the reference output, as planned.

### Step 3: drift before the test window
Weekly PSI against validation, days 7–62 (`reports/phase6/drift/fresh-v3-days7-62-weekly.json`):

- Only the warm-up weeks drift. `merchant_cb_rate_30d` is 0.67 in days 7–13 and 0.19 in
  days 14–20. `card_log_devices` is 0.29, then 0.09.
- Every feature is below 0.03 from day 28 through day 62, the stability window included.
- This reproduces ADR-0022's evidence on a new seed.
- One slow trend: `card_log_devices` rises 0.004 → 0.013 → 0.028 over the three weeks after
  validation. That is still "stable" but monotone (OI-12).

### Step 4: decision. **No champion is promoted.**

Under the rule of ADR-0015 §4, the champion is the cheapest candidate that is both not
significantly worse than the leader and feasible (G5, G6 and G7). Validation primary metric
(recall at 0.1 % FPR) and gates:

| candidate | primary | tied with leader | G5 | G6 p50 / p99 (engine) | G7 review / decline ratio | feasible |
|---|---|---|---|---|---|---|
| ensemble (leader) | 0.857 | — | ✓ | 11.7 / 15.2 µs (native) | 1.14 / **1.51** | ✗ |
| mlp | 0.855 | yes | ✓ | 4.1 / 5.0 µs (native) | 1.15 / **1.49** | ✗ |
| hgb | 0.833 | no | ✓ | 12.1 / 15.8 µs (native) | 0.95 / 1.21 | ✓ |
| random forest | 0.812 | no | ✓ | **3.95 / 4.11 ms** (python) | 0.97 / 1.20 | ✗ |
| logreg | 0.778 | no | ✓ | 3.0 / 3.4 µs (native) | 1.10 / **1.50** | ✗ |

The two models that tie for the lead both fail G7 at the decline level. The one model that
passes every gate, hgb, is significantly worse than the leader. So there is no promotion:
the policy refused rather than promote a model whose decline threshold it expected to
overrun. The degraded role went to `hgb_t0` (the only candidate in its pool not
significantly worse), registered in `models/fresh-v3/registry`. The development registry
was not touched.

### Test window (days 63–76), opened once
PR-AUC on eventual labels, with 95 % card-cluster bootstrap intervals:

| model | PR-AUC (eventual) | PR-AUC (ground truth) | recall at review / decline |
|---|---|---|---|
| ensemble | 0.738 [0.690, 0.784] | 0.949 | 0.936 / 0.888 |
| mlp | 0.733 [0.686, 0.776] | 0.941 | 0.935 / 0.886 |
| hgb | 0.722 [0.674, 0.765] | 0.937 | 0.927 / 0.882 |
| logreg | 0.653 [0.597, 0.710] | 0.881 | 0.882 / 0.799 |
| hgb_t0 (degraded) | 0.264 [0.220, 0.302] | 0.358 | 0.593 / 0.343 |

The three leading models' intervals overlap widely. hgb's point estimate is 0.017 below the
ensemble's.

### Did G7 predict test behaviour?
G7 ratio on the stability window, and the realised FPR ratio on the test window for the same
frozen thresholds (`reports/phase6/fresh-v3/g7-vs-test.json`):

| model | G7 review | test review: eventual / ground truth | G7 decline | test decline: eventual / ground truth |
|---|---|---|---|---|
| ensemble | 1.14 | **1.26** / 1.21 | **1.51** | **1.56** / 1.06 |
| mlp | 1.15 | **1.26** / 1.21 | **1.49** | **1.52** / 1.02 |
| hgb | 0.95 | 0.83 / 0.78 | 1.21 | 1.06 / 0.58 |
| logreg | 1.10 | 1.15 / 1.10 | **1.50** | **1.32** / 0.85 |
| random forest | 0.97 | 0.94 / 0.89 | 1.20 | 0.96 / 0.47 |

- **On labels, which is what G7 measures, yes.** At the decline level, G7's pass or fail
  matched the realised test outcome for all five candidates. Its ratios tracked the test
  ratios within 0.03–0.18. At the review level, G7 passed the ensemble and mlp (1.14, 1.15),
  but both overran slightly on test (1.26 against 1.25). This is the same tendency as the
  Phase 4 champion's 1.18 %. Removing `card_age_days` (spec v3) did not remove it.
- **On ground truth, the decline excess mostly disappears.** At the decline threshold, a
  large share of the "false positives" counted against labels are true fraud that was never
  reported, or not reported by the cutoff. Every decline ratio on ground truth is ≤ 1.06.
  G7 as defined treats unreported fraud as a cost. That is the right measure for an
  operator, who never sees ground truth. But it means the decline gate measures label
  completeness among the highest scores as much as threshold stability. Which FPR a budget
  should be held to is a policy decision for the owner (OI-13). It cannot be changed for
  this dataset, which is now burned.

### What this does and does not show
- **It does show** that policy v3 works as specified. G6 removed a model with no fast serving
  path, and G7 removed the models whose label-based decline FPR overran a week later and
  again on test.
- **It does not show** that hgb would have been a good champion. The rule never selects it,
  and any argument for selecting it now would be made after seeing the test results.
- **One seed, one simulator.** The limits stated above apply.
