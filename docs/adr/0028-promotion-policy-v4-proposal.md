# ADR-0028: Promotion policy v4 (proposed): review-band improvement, tie-robust thresholds, card-anchored rollback

- **Status:** Proposed (2026-12-12). Needs the owner's acceptance before any fresh holdout is
  generated or evaluated under it. Policy v3 stays the default until then.
- **Resolves (if accepted):** OI-15, OI-16, OI-17
- **Builds on:** ADR-0015 (policy v1, the gates), ADR-0020 (v3: G6, G7), ADR-0019 (parity
  contract), ADR-0025 (labels), ADR-0026 (controller, guard), ADR-0027 (drift experiment)

## Context

The pre-registered drift experiment (ADR-0027) found three limitations of policy v3 and its
guard:

1. **Improvement is judged only at the decline level.**
   - **What happened:** a challenger trained on a new fraud type gained +0.090 review
     recall [+0.068, +0.115] and passed G2–G7. It was rejected by G1, because its gain at
     0.1 % FPR was +0.007 [−0.014, +0.029] (OI-15).
   - **Why it matters:** fraud that a model first learns to *review* rather than *decline*
     can never justify a promotion under v3.
2. **Thresholds coincide with calibrated values that carry mass.**
   - **Cause:** `threshold_for_fpr` returns a validation score, and isotonic calibration
     produces plateaus. So the review threshold *is* a plateau value: 21 % of all traffic
     scores exactly that value, and `p > thr` excludes it.
   - **Risk:** ADR-0019's parity contract allows calibrated probabilities to differ by up to
     1e-5 between engines, and decisions to differ for rows that close to a threshold. Under
     a tie this large, the contract would permit a fifth of traffic to change decision
     (OI-17).
3. **The paired-canary band cannot see a 30 % drop in review flags** (OI-16).
   - **The ×4 fault:** threshold ×4 moved review flags by ×0.70, and legitimate retrains
     moved them by ×0.72–×1.30 (post-hoc).
   - **The ×1.25 and ×2 faults** changed no review decision at all: those thresholds moved
     inside the gap between two calibrated values.

The owner's constraints for this ADR (2026-12-12):
- operational risk requirements are not weakened to obtain promotions;
- earlier results and evaluation records are preserved;
- v4 is proposed **before** any fresh holdout is evaluated.

## Proposal (fixed before the counterfactual replay below was run)

Everything not listed here is v3 unchanged:
- G2 to G6;
- **G7 unchanged:** realised FPR on the stability window, operator labels, against
  1.25× the nominal budgets;
- the budgets (0.1 % decline, 1 % review);
- the cost order and the selection rule;
- the bootstrap (500 card-cluster replicates, seed 20261211);
- the layout.

**V4-1. G1 accepts a significant improvement at either operating point.**
- **Rule:** G1 passes if, for the decline level *or* the review level,
  Δrecall ≥ 0.01 and the bootstrap 2.5th percentile of Δ is > 0.
- **Multiplicity:** v3 tested one hypothesis at one-sided α = 0.05. v4 tests two, and
  Bonferroni splits α so that the chance of claiming a spurious improvement stays ≤ 0.05.
  The decline route is therefore *stricter* than in v3 (2.5th percentile instead of the 5th).

**V4-2. New gate G2b, decline non-inferiority.**
- **Rule:** the 5th percentile of Δ(decline recall) must be ≥ −0.02. This is the margin
  ADR-0015 already uses for review recall (G2) and PR-AUC (G3).
- **Why it is needed:** v3 needed no such gate, because it required a decline improvement.
  v4 does not, so without G2b a review-level gain could be bought with a decline-level loss.

**V4-3. Tie-robust thresholds for every bundle fitted under v4.**
- **Rule:** after `threshold_for_fpr` (and the joint rules threshold) picks a validation
  calibrated value *v*, the shipped threshold is the midpoint, in logit space, between *v*
  and the smallest validation calibrated value strictly above *v*. If there is none, *v* is
  kept.
- **Effect:** every validation row gets the same decision as under v3, by construction (it
  is asserted). Rows tied at *v* are now far from the threshold rather than on it.
- **Reproducibility:** v2 and v3 bundles keep their placement, so their records rebuild
  unchanged.

**V4-4. New feasibility gate G8, decision robustness.**
- **Rule:** at each threshold *t* of the shipped policy, the share of validation rows with
  |p/t − 1| ≤ 1e-6 must be ≤ 1e-4.
- **Why 1e-6:** about 8 float32 ulps. Model scores derive from float32 features, so a
  difference this small says nothing about risk.
- **Why 1e-4:** 1 % of the review budget's alert volume. Numerics may decide at most that
  share of alerts.
- **What it targets:** ties at a threshold, not dense continuous scores. It is checked like
  G5–G7: a candidate that fails is not eligible.

**V4-5. Guard v2: a card-anchored ratio alongside the paired band** (amends ADR-0026; ships
with v4).
- **The ratio,** for each level *l* (review, decline):
  A_l = (n_new,l / n_old,l) × (f_old,l / f_new,l).
  - *n* is the flag count on the same live rows;
  - *f* is each bundle's validation flag rate from its own card (`reference_profile.flag_rates`).

  This compares each model's live behaviour with the behaviour it was judged on, so
  operating-point differences fixed at validation cancel out.
- **Breach rule:** a breach requires the 99 % interval of A_l to lie entirely below 0.8 or
  entirely above 1.25.
  - *Interval:* normal approximation on log A, with variance 1/(n_new+0.5) + 1/(n_old+0.5).
    Treating the paired counts as independent overstates the variance, which is
    conservative against false rollbacks.
  - *Band:* 1.25 is G7's tolerance, and 0.8 its reciprocal.
- **Unchanged:** the check points, `min_rows`, `bake_rows`, and the paired band [0.5, 2.0].
  A breach of either rolls back.

**Considered and not proposed:**
- **Relaxing G7, or computing it on ground truth.** That weakens a risk requirement, and the
  owner's decision (ADR-0025) keeps operator labels primary.
- **ADR-0025's equal-label-age comparison.** It does not remove the excess: 1.24–1.33×
  remains.
- **A 14-day stability window to reduce G7's sampling variance.** It would delay every
  retrain's selection data by 7 more days (OI-18). Recorded as an option, with G7's
  interval reported (below) to size it.
- **Narrowing the paired band.** Legitimate retrains reach ×0.72, so any lower bound that
  catches ×0.70 rolls them back.

## Investigation (exploratory, on burned data)

The replay uses the two ADR-0027 arms, recorded as burned in the evaluation ledger. **It
cannot confirm v4**: it shows what v4 would have done, and whether it would have done harm,
on the data that motivated it.

- **Which decisions:** each scheduled decision, days 98–154 in both arms, is replayed
  sequentially (the incumbent changes if v4 promotes).
- **Provenance:** v3 is recomputed and must reproduce the recorded gate values exactly.
- **For every candidate:** threshold-tie shares, G8 under both placements, and G7's 90 %
  card-cluster interval.
- **For every v4 promotion:** the promoted model against the one it replaced, on the
  following weeks, on eventual labels and ground truth (diagnostic).
- **Guard v2:** the nine legitimate challengers and the ADR-0027 faults are baked under
  it.

Results are appended below. The parameters above are not changed after seeing them.

## Evaluation plan (to be pre-registered on acceptance)

If the owner accepts v4:
- **Data:** a new seed of the ADR-0027 design (both arms; the same schedule and faults).
- **Process:** hypotheses fixed and hashed before generation, then the run, with policy v4
  and guard v2.
- **What it must show, together:**
  - recovery on the drift arm;
  - no promotion on the control arm that the following weeks show to be worse;
  - zero false rollbacks;
  - the ×4 threshold fault rolled back.
- **Not yet:** no seed is chosen and no data is generated until then.

---

## Results of the investigation (appended 2026-12-12, after the replay)

`scripts/policy_v4_replay.py` produced
[`reports/policy-v4/replay.json`](../../reports/policy-v4/replay.json) in 36.7 min. Run with:

```
uv run --extra ml python scripts/policy_v4_replay.py models/exp6b/20261212T032955Z reports/policy-v4
```

This is **exploratory, on burned data, and decides nothing.** The ledger records it as such.
The v4 parameters above were not changed after these results.

### Provenance

v3 was recomputed at all **18 of 18** decisions (9 per arm). Every recorded gate value was
reproduced exactly; the script fails on any mismatch. The v4 bootstrap selected HGB in both
arms, as v3 did.

### What v4 would have done

| | control (no new fraud) | drift (mimicry from day ~119) |
|---|---|---|
| v3 promotions | 0 of 9 | 0 of 9 |
| v4 promotions | **0 of 9** | **1 of 9**: day 154, HGB, via the review route |
| v4 decisions blocked by G7 (unchanged) | 5 | 4 |
| v4 decisions where the challenger failed G1 at both levels | 4 | 4 |

**The one promotion (drift, day 154).**
- **G1, review route:** Δ review recall +0.090, 97.5 % interval [+0.062, +0.119].
- **G1, decline route:** +0.007 [−0.023, +0.034], so it did not pass.
- **Other gates:** G2b decline non-inferiority passed (p05 −0.014). G3 to G8 passed.
- **Guard:** both v1 and v2 passed it (anchored ratios 1.03 and 1.01).

v3 rejected the same challenger on G1 alone, matching its ADR-0027 record. The promoted model
against the model it replaced, days 154–161: one week only, since the data ends at day 161.
These days are burned.

| days 154–161, 557,711 rows | replaced | promoted (v4) |
|---|---|---|
| review recall, eventual labels | 0.774 [0.749, 0.797] | **0.915** [0.898, 0.930] |
| review recall on mimicry (n = 231) | 0.065 [0.040, 0.104] | **0.883** [0.835, 0.918] |
| decline recall, eventual labels | 0.730 [0.703, 0.755] | 0.746 [0.720, 0.770] |
| review FPR (budget 0.01) | 0.0077 | 0.0095 |
| decline FPR (budget 0.001) | 0.00067 | 0.00050 |
| PR-AUC, eventual labels | 0.579 | 0.676 |
| review recall, ground truth (diagnostic) | 0.837 | 0.977 |

**Assessment:**
- The promotion is the recovery that ADR-0027's H5 asked for: it would have been reached at
  decision 154.
- It was bought with review capacity inside the budget: review FPR rose from 0.77 % to
  0.95 %, under 1 %. Nothing was bought at the decline level.
- Recovery came only at decision 154, the first decision whose training window contains the
  mimicry. That is the layout lag of OI-18(2), which v4 does not address.

**No harmful promotion.** The control arm promoted nothing. v4 added no promotion that
v3's gates would have blocked, apart from its own route at day 154.

### G8 and threshold placement (V4-3, V4-4)

Each of the 36 candidate fits per arm-and-policy pair (2 families × 9 decisions × 2 arms)
was checked:

| placement | G8 passes | worst tie share | median tie share |
|---|---|---|---|
| v1–v3 rule (threshold = a validation score) | 3 of 36 | 0.199 (control) | 0.004 |
| v4 maximum margin | **36 of 36** | 0 | 0 |

- **Current rule:** under the v1–v3 rule, nearly every isotonic fit places a threshold on a
  plateau. That is OI-17's finding, now shown at every retrain rather than for one champion.
  The worst case puts **20 % of validation rows** at the review threshold.
- **Platt fits:** HGB chose Platt calibration at 3 of 18 decisions. Those fits have no
  plateaus, and they pass under either rule.
- **Decisions unchanged:** maximum-margin placement changed no validation decision at any
  fit. This is asserted in `fit_policy`.

### G7 (unchanged by v4): what its blocks mean

- **The gate:** G7 tests the point estimate of the decline FPR ratio against 1.25.
- **The interval:** across 18 decisions and 2 families, the 90 % card-cluster interval
  (200 replicates) lay wholly above 1.25 in only **2 of 36** candidate fits.
- **What the blocks are:** most of the 9 decisions that G7 blocked are therefore not
  distinguishable from the 1.25 limit at 90 %.

**Not proposed:** v4 does not change G7, because the owner kept it as an operational risk
requirement (OI-13). This finding goes to the owner as evidence for that decision. It is not
a reason to relax G7.

### Guard v2 (V4-5)

- **Legitimate challengers:** 18 of 18 passed under both guards (9 per arm), and so did the
  day-154 promotion.
  - Zero false rollbacks.
  - Raw ratios ranged 0.69–1.30; anchored ratios 0.95–1.22.
  - The closest anchored interval reached 0.819 at the lower edge.
- **Faults:**

| fault | guard v1 | guard v2 |
|---|---|---|
| permuted, thresholds ×0.25, ×0.5, ×0.8 | breach at 50k rows | breach at 50k rows |
| thresholds ×1.25, ×2 | passed (review ratio 1.00) | passed (anchored 1.00) |
| **thresholds ×4** | passed (review 0.70) | **breach at 60k rows**: review anchored 0.671, interval [0.564, **0.799**] |

**Assessment:**
- **×4:** guard v2 catches it, but only just. The upper bound is 0.799, against a band edge
  of 0.80.
- **×1.25 and ×2:** these change no review flags on this champion. They raise the threshold
  inside a plateau gap, so traffic is unchanged and there is nothing to catch. They are not
  evidence that under-flagging is caught or missed.
- **Margin:** the ×4 catch is not robust. Another model or seed could pass it. The
  pre-registered run below tests it as a requirement, not as a hope.

### Conclusion of the investigation

On burned data, v4 does what its proposal claims:
- it would have recovered from mimicry at the first decision able to;
- it changed nothing in the control arm;
- it removed threshold ties entirely;
- guard v2 caught the fault guard v1 missed, without a false rollback.

It does not show that v4 is better on data it has not seen. **Status remains Proposed.**

**The owner's decision:**
1. accept v4 for the pre-registered evaluation plan above (new seed, hypotheses hashed
   first), or
2. amend it.

Until then the default policy stays v3 and the guard default stays v1.

**Not addressed by v4:**
- G7's blocks (OI-13, owner-decided);
- the layout lag, OI-18(2).

### Owner's decision (2026-12-12)

> "Approve policy v4 for a fresh pre-registered experiment, retaining the existing
> false-positive budgets and stability requirements. Only adopt it as the default if
> independent validation supports the change."

**Status:** **accepted for independent validation**, not adopted.
- The defaults stay policy v3 and guard v1.
- The validation is [ADR-0030](0030-policy-v4-independent-validation.md): a new seed,
  criteria A1–A4 and the decision rule fixed and hashed before generation.
- The FPR budgets and G7 are unchanged, as v4 already proposed.

### Outcome of the independent validation (2026-12-12)

[ADR-0030](0030-policy-v4-independent-validation.md), run on fresh seed 20261214:
**not adopted.**
- **A1 (recovery) failed:** v4 promoted nothing on the drift arm. Its G1 change worked: the
  day-147 challenger passed G1 through the review route, +0.098 review recall. It then
  failed G2b (decline non-inferiority, p05 −0.025) and G3 (PR-AUC, p05 −0.025), and at day
  154 G7 blocked every candidate.
- **A4 held:** guard v2 caught ×2 and ×4.
- **A2 and A3 held vacuously:** there were no promotions.

v4 stays in `POLICIES[4]` and guard v2 behind `--anchored`. Neither is a default.

**Status:** Proposed → **Rejected as default** (validated; criteria not met).
