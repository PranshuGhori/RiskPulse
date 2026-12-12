# ADR-0027: Controlled drift experiment for the retraining controller (pre-registered)

- **Status:** accepted. Pre-registration: this file, the two arm configs and the
  experiment code were hashed (`reports/phase6b/preregistration-0027.sha256`) before any
  experiment data was generated. Results are appended under "Results" without editing
  anything above it.
- **Date:** 2026-12-12
- **Tests:** ADR-0026 (controller, bake guard, rollback)
- **Resolves:** OI-11 (with ADR-0026)

## Question

Does the retraining controller retrain when it should and not when it shouldn't, and does
retraining recover quality after a harmful change? Does automatic rollback catch broken
promotions without rolling back sound ones? And how do the answers depend on the strategy?

## Design

**Two arms, one seed (20261213), 161 days, 50,000 customers.** The simulator draws every
random number from a stream keyed by (seed, phase, day, stream), so the arms are identical
until their configurations diverge:

| arm | days 0–97 | days 98–111 | day 112 onward |
|---|---|---|---|
| control (`exp6b-control.yaml`) | no mimicry fraud | unchanged | unchanged |
| drift (`exp6b-drift.yaml`) | identical to control | **benign:** holiday spending (+25 % amounts, +30 % online) | **harmful:** mimicry fraud, a type absent until now, at 3× the default rate |

**Schedule** (ADR-0026 layout, 35-day burn-in):
- **Bootstrap** at day 91. Training on days 35–62, validation 63–69, stability 77–83, as-of
  labels at day 91. Before day 98 nothing differs between the arms, so the bootstrap
  champion must be byte-identical in both.
- **Decisions** on days 98, 105, …, 154 (nine).
- **Evaluation:** every week [d, d+7) for d = 91, 98, …, 154 (ten weeks), scored by the
  champion serving after the decision at d.

**Strategies,** each in its own registry, over both arms: `static` (bootstrap only),
`scheduled` (weekly), `triggered` (drift or performance trigger, 3-day cooldown).

**Controller and guard parameters:** exactly ADR-0026's defaults:
- candidate families: `logreg` and `hgb` (plus `hgb_t0` for degraded mode), with policy v3
  unchanged;
- triggers: PSI 0.25 on ≥ 2 features or score PSI 0.25; recall ratio < 0.90 or FPR ratio
  > 1.25 at a 7-day label horizon;
- paired canary: band [0.5, 2.0], verdicts from 50,000 rows, checks every 10,000, a bake
  passes at 200,000;
- a bake replays the first 3 days after the decision.

TensorFlow families are left out for compute: one experiment trains about 18 times.

**Fault injection** (control arm): the bootstrap champion is force-promoted over itself in
broken variants, then baked on days 105–107:
- feature columns permuted (seed 0);
- review and decline thresholds × 0.25, 0.5, 0.8, 1.25, 2 and 4.

Each runs in its own registry.

**One command:** `make drift-experiment` (`riskpulse experiment drift`) generates both
arms, backfills them with the reference engine (bit-identical to Spark, ADR-0023), runs
everything and writes `reports/phase6b/drift-experiment/` (report, `results.json`, SVG
charts). Registries go to a fresh `models/exp6b/<UTC>/`.

## Outcomes

- **Primary:** weekly review recall of the serving champion on eventual labels (the
  operator's view after the fact) for the post-change weeks 119–160 of the drift arm, per
  strategy.
- **Secondary:**
  - review and decline FPR on eventual labels;
  - review recall on mimicry (ground truth: the type is defined by the simulator);
  - PR-AUC;
  - every trigger value at every decision;
  - retrains, promotions, shadow and bake verdicts;
  - fault verdicts and rows to verdict;
  - wall time.
- **Diagnostic** (ADR-0025): ground-truth recall and FPR.

**No significance tests between strategies:** it is one run per arm. Weekly recalls carry
binomial 95 % Wilson intervals, which ignore card clustering and are therefore too narrow.
They are a guide to noise, not a test.

## Hypotheses and predictions (written before the data existed)

**H1 (reproducibility).** The bootstrap champion is the same bundle (same content hash) in
all six arm × strategy runs.

**H2 (benign drift does not trigger).** On the drift arm, the performance trigger does not
fire at decisions 105 and 112, whose cohorts lie before day 98 (so it cannot fire there),
nor at 119, whose cohort [105, 112) is holiday traffic.
- **Prediction for the drift trigger:** the holiday does not reach PSI 0.25 on two
  features. A 25 % amount shift is about 0.22 in log-amount, and the online share moves from
  roughly 25 % to 32 % (PSI ≈ 0.02).
- If the drift trigger does fire, that is a recorded false alarm of input-drift triggers,
  not a model failure. Policy v3 then decides whether anything is promoted.

**H3 (harmful drift is detected, late).** On the drift arm, the performance trigger fires
first at decision 126, the first whose cohort [112, 119) contains mimicry, and not
earlier. Detection lag ≥ 14 days is structural: 7 days of cohort plus a 7-day label
horizon.
- The drift trigger is not predicted to fire on mimicry (by construction, it imitates the
  card's normal behaviour).
- **H3 fails if:**
  - the performance trigger never fires on the drift arm after day 112; or
  - it fires on the drift arm before 126.

**H4 (control is quiet).** On the control arm, the `triggered` strategy retrains at most 2
of its 9 decisions. Each retrain's trigger evidence is reported.

**H5 (recovery is slow, by layout).** On the drift arm:
- `static` review recall in weeks 119–160 stays below its weeks 91–111 mean;
- a model trained at decision *D* has no training row after *D* − 28, so no retrained model
  can have trained on mimicry before decision 147 (training days 91–118, which contain
  112–118).

**Prediction:** neither retraining strategy's mimicry recall exceeds static's before week
147. From week 147 on, at least one retraining strategy's mimicry recall is above static's.
**This is a prediction about the v3 layout, not a target.** If it fails, the report says so.

**H6 (guard).**
- **(a) No false rollbacks:** zero bakes of a legitimate promotion breach, in any arm or
  strategy.
- **(b) Gross faults are caught:** permuted features and threshold ×0.25 and ×4 breach, and
  are rolled back to the base bundle, before the first 100,000 rows.
- **(c) Sensitivity limit:** ×0.8 and ×1.25 are expected to stay inside the band. They are
  reported as the guard's limit, not as failures. ×0.5 and ×2 are not predicted.

## What will not be done

- Parameters will not be changed after seeing results, in this run or a re-run of it.
- A failed hypothesis is reported as such. Any change it motivates is a new ADR, tested on
  new data.

## Results

Appended after the run, below.

---

*Everything above this line is the pre-registered text, byte for byte: its first 6711 bytes hash to the value in `reports/phase6b/preregistration-0027.sha256`. Check it with `head -c 6711 docs/adr/0027-controlled-drift-experiment.md | shasum -a 256`. Everything below was appended after the run.*

### Run of 2026-12-12

**Run.** `riskpulse experiment drift`, 37 min 37 s on the 8 GB M3: generation and backfill of
both arms (12.83M transactions each), 18 retrains of about 45 s each, every evaluation, and
the fault injection. Every pre-registered file still matches its recorded hash. Seven are
checked with `shasum -a 256 -c reports/phase6b/preregistration-0027.sha256`. This ADR is the
eighth: the whole-file check fails because the results are appended, and its first 6,711
bytes match (see the line above).
Both arms' evaluation days (91–160) are recorded in `reports/evaluation_ledger.jsonl` as
opened, deciding nothing. Seed 20261213 is burned: any re-run, for example of a policy v4
(OI-15), uses a new seed.
- **Report:** [`REPORT.md`](../../reports/phase6b/drift-experiment/REPORT.md), with every
  decision, trigger value and weekly metric, and `results.json`.
- **Charts:** [drift-arm review recall](../../reports/phase6b/drift-experiment/drift-review-recall.svg),
  [mimicry recall](../../reports/phase6b/drift-experiment/drift-mimicry-recall.svg),
  [drift-arm review FPR](../../reports/phase6b/drift-experiment/drift-review-fpr.svg),
  [control-arm review recall](../../reports/phase6b/drift-experiment/control-review-recall.svg).

| hypothesis | outcome |
|---|---|
| H1 reproducibility | **Held.** Bootstrap champion `094039e81676d58c` (HGB, isotonic) in all six arm × strategy runs. The drift arm's was trained independently on its own data. |
| H2 benign drift does not trigger | **Held.** On holiday traffic the drift trigger never fired: the largest feature PSI was 0.064 and score PSI 0.006. The performance trigger did not fire either: at decision 119 (cohort [105, 112), holiday) the recall ratio was 0.971 and the FPR ratio 1.076. |
| H3 harmful drift detected, late | **Held exactly.** The performance trigger first fired at decision 126 (recall ratio 0.828), 14 days after onset, and at every decision after it (0.85, 0.89, 0.89, 0.86). It never fired before 126 on the drift arm, and never on control. The drift trigger never fired on mimicry. |
| H4 control is quiet | **Held.** `triggered` retrained 0 of 9 times on control: recall ratios 0.975–1.001, FPR ratios 0.935–1.024. |
| H5 recovery | **Partly failed.** The degradation held: `static` review recall in weeks 119–160 averaged 0.812 against 0.937 in weeks 91–111. Before week 147 retraining did not beat static, as predicted, though trivially. **The recovery prediction failed:** no retrained model was promoted in either arm, by either strategy (18 scheduled and 5 triggered attempts), so from week 147 no strategy's mimicry recall was above static's. The reasons are below. |
| H6a no false rollbacks | **Vacuous:** there was no legitimate promotion, so no legitimate bake, and zero bakes breached. A post-hoc diagnostic (below) supplies the evidence that was missing. |
| H6b gross faults caught | **Partly failed.** Permuted features (ratios 109× review, 561× decline) and ×0.25 (34×) breached at the first check point (50,000 rows). Each was rolled back to the base bundle, `3f2f1b15…`: the bootstrap champion's model, re-registered in the separate fault registry with a minimal card (the bundle ID covers the card). **×4 passed** (ratios 0.70 and 0.87). |
| H6c sensitivity limit | ×1.25 passed as predicted. **×0.8 breached** (review ratio 27×), where it was predicted to pass. ×0.5 breached and ×2 passed (neither was predicted). |

**The cost of the change (drift arm, `static`).** Review recall on eventual labels:
- days 91–111: 0.936, 0.950, 0.926 (mean 0.937);
- weeks 112–160: 0.780, 0.809, 0.848, 0.819, 0.826, 0.799, 0.774 (weeks 119–160 mean 0.812);
- control over the same weeks: 0.922–0.943.

Recall on mimicry stayed at 2–7 % (157–264 mimicry fraud transactions per week). Review FPR
(0.75–0.94 %) and decline FPR (0.067–0.088 %) stayed within budget: the model kept its false
positives and missed the new fraud.

**Why H5 failed: policy v3 blocked every challenger,** for two reasons.
1. **G7 at decline** blocked the selection outright at decisions 98, 112, 140 and 147
   (decline ratios 1.32–1.41 for HGB). This is ADR-0025's label-completeness effect, on a
   new dataset.
2. **G1 judges improvement only at the decline operating point.** At decision 154 (training
   on days 98–125, including two weeks of mimicry) the HGB challenger passed G2–G7. Its
   review-level recall was **+0.090 [+0.068, +0.115]** above the incumbent on the shared
   validation window. But its primary metric, recall at 0.1 % FPR, was +0.007
   [−0.014, +0.029]: not a significant improvement, so G1 failed and the incumbent was
   kept. The new fraud is recoverable in the review band, which the primary metric does not
   measure.

At decisions 126 and 133 the challengers were genuinely worse on the primary metric (G1
Δ −0.017 and −0.009). Their training windows still ended before day 112.

**Post-hoc diagnostic for H6a** (not pre-registered;
[`posthoc-canary.json`](../../reports/phase6b/drift-experiment/posthoc-canary.json),
`scripts/exp6b_posthoc_canary.py`).
- **Method:** each drift-arm decision's HGB challenger is retrained deterministically and
  baked against the bootstrap champion on the 3 days after the decision, with the same band.
- **Result:** all nine pass, with review ratios 0.72–1.30 and decline ratios 0.94–1.16,
  across the holiday and mimicry weeks. Legitimate model changes sit well inside
  [0.5, 2.0]. Gross faults sit at 27×–561×.

**Why the threshold faults are asymmetric.**
- **The scores are coarse.** Isotonic calibration gives the champion 35 distinct calibrated
  values. Its review threshold, 0.000374, *is* one of them, and 21 % of all traffic (48,149
  of 231,309 rows on days 105–107) scores exactly that value. The next value up is 3.57×
  higher.
- **So raising the threshold** by any factor below 3.57 changes nothing, and ×4 drops review
  flags by only 30 %.
- **Lowering it by 20 %** puts 25 % of all traffic into review.
- **Engines agree.** The native and Python engines agree exactly on these rows (0 decision
  mismatches; the largest score difference is 0). This is not a defect today, but the
  decision boundary carries a fifth of the traffic (OI-17).

**Slow covariate drift without quality loss (OI-12).** Against the champion's reference
(validation days 63–69), on the control arm, PSI rises steadily:
- `card_log_devices`: 0.029 (days 91–97), 0.103 (119–125), 0.212 (147–153);
- `log_km_from_centroid`: 0.023, 0.076, 0.138.

Recall on control did not move (ratios 0.975–1.001). The 0.25 threshold would have been
crossed within weeks. With a second feature over 0.25 the drift trigger would retrain for a
shift that costs nothing.

### Consequences of the run

- **What this experiment showed** (single run, no significance tests):
  - the controller, triggers, cooldown, conditional promotion, bake and rollback work as
    designed;
  - the performance trigger is specific: 0 false fires in the 13 decisions where it should
    stay quiet (9 control; 4 drift before day 126, the holiday cohort included);
  - it is sensitive with a structural 14-day lag;
  - the paired canary separates gross faults from legitimate changes by more than an order
    of magnitude.
- **What it found against the design:** under policy v3, retraining cannot recover from a
  new fraud type that is caught in the review band rather than the decline band. On the
  experiment's evidence that is G1 (decline-only improvement) and G7 at decline
  (ADR-0025). These are policy findings, and policy v3 is not changed here. Candidate
  changes for a policy v4 are recorded as OI-15 and, like ADR-0025's, need their own ADR
  and unread data.
- **The guard's blind spot is under-flagging.** Thresholds that rise into a gap of the
  calibrated distribution barely change the flag rates. Fewer alerts is the dangerous
  direction for fraud, and the paired canary does not see it below roughly a 2× drop.
  Recorded as OI-16, together with OI-17 (decision thresholds on a plateau).
