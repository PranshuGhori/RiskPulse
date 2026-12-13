# Experiments and the recovery record

**What this is:** every evaluation that opened held-out data, and the full record of the
attempts to make retraining recover from a new fraud pattern. **None of those attempts
succeeded.** Policy v3 stays the default promotion policy, and guard v1 the default bake
guard.

**The rule** (owner, 2026-12-12): no further policy tuning against data that has already
been evaluated. A future attempt needs its own ADR, the owner's approval, hypotheses hashed
before generation, and a seed that has never been used.

## How evaluations are kept honest

- **Pre-registration.** Hypotheses, configs and decision rules are hashed before any data
  is generated: `reports/*/preregistration-*.sha256`. Results are appended below the hashed
  bytes of the ADR and never edited into them.
- **The ledger.** `reports/evaluation_ledger.jsonl` records every opening of held-out labels,
  before they are read. It is append-only, and `already_burned: true` marks a re-opening.
- **Checks.** `make verify-records` (also in CI) checks every pre-registration hash and that
  the ledger has only been appended to.
- **Burned data reports, never selects** (ADR-0015). A window whose labels were looked at
  can report results, but it cannot choose a model or tune a policy.

## The register

| # | ledger | data (seed) | what it decided | outcome |
|---|---|---|---|---|
| 1 | 1–2 | Phase 2 simulator test weeks; ULB time split | baselines; external validity of the modelling code | logreg champion (spec v1); HGB PR-AUC 0.818 on ULB |
| 2 | 3–5 | Phase 2 test weeks again (spec v2), **burned** | Phase 3–4 champions under policies v1, v2 | ensemble champion (policy v2), reported on burned weeks |
| 3 | 6–7 | fresh-v3 dataset, test days 63–77 ([ADR-0024](adr/0024-fresh-holdout-evaluation-under-policy-v3.md)) | first fresh holdout under policy v3 | **no champion promoted**: the leaders failed G7 at decline. The gate's verdict matched test |
| 4 | 8–9 | drift experiment, seed **20261213** ([ADR-0027](adr/0027-controlled-drift-experiment.md)) | can the controller detect and recover from new fraud? | **detection held, recovery failed** (below) |
| 5 | 10–11 | the same days again, **burned** ([ADR-0028](adr/0028-promotion-policy-v4-proposal.md)) | exploratory: what would v4 have done? | decides nothing. v4 would have recovered at day 154 |
| 6 | 12–13 | v4 validation, seed **20261214** ([ADR-0030](adr/0030-policy-v4-independent-validation.md)) | adopt v4 and guard v2 as defaults? | **not adopted**: no promotion (below) |

Seeds 20261213 and 20261214, and every window above, are burned.

## The recovery attempts

**The problem** (ADR-0027). The drift arm introduces a "mimicry" fraud type from day 112. The
serving model catches 2–7 % of it. Review recall falls from 0.937 to 0.812 (weekly means),
while its false-positive rates stay within budget: it misses the new fraud quietly.

**Detection works.** The label-matured performance trigger fired at the first decision the
7-day label horizon allows (day 126, recall ratio 0.828), and at every decision after it. It
had 0 false fires on control traffic or the holiday.

### Attempt 1: policy v3 (ADR-0027, seed 20261213)

- **Result:** 0 promotions in 23 retrains (18 scheduled, 5 triggered) across both arms.
- **Why:**
  - **G7** (realised FPR stability, operator labels) blocked selection at decisions 98,
    112, 140 and 147.
  - **G1** judged improvement only at the decline operating point. At decision 154 the HGB
    challenger gained **+0.090 [+0.068, +0.115] review recall**, but its primary metric
    gained +0.007 [−0.014, +0.029], not a significant improvement. G1 failed and the
    incumbent stayed.
- **Lesson:** the new fraud is recoverable in the review band, which the primary metric did
  not measure.

### Attempt 2: policy v4, counterfactual on burned data (ADR-0028)

- **Changes (v4):**
  - G1 may pass through the review route;
  - a decline non-inferiority gate (G2b);
  - max-margin threshold placement;
  - guard v2 (anchored), which sees under-flagging.
- **Hashing:** the proposal was hashed **before** the replay.
- **Replay:** on the burned days of attempt 1, v4 would have promoted once (drift arm, day
  154, review recall +0.090), and nothing on control. Over days 154–161, mimicry review
  recall would have gone from 0.065 to 0.883.
- **Status:** exploratory. It cannot justify adoption, because these days had already been
  evaluated.

### Attempt 3: policy v4, independent validation (ADR-0030, seed 20261214)

- **Adoption criteria:** pre-registered with four criteria (A1–A4). The owner kept the
  existing false-positive budgets and stability requirements.
- **Result:** **0 promotions.** A1 (recovery) failed; A2 and A3 held only vacuously; A4
  (under-flagging caught by guard v2) held.
- **What worked:** at day 147, the first decision whose training window contains the new
  fraud, the challenger **passed G1 through the review route** (+0.098 [+0.072, +0.124]).
- **What blocked it:** two non-inferiority gates, each missed by about half a point:
  - G2b, decline (p05 −0.0250 against a −0.02 margin);
  - G3, PR-AUC (p05 −0.0253 against −0.02).

  At day 154 G7 blocked every candidate.
- **Conclusion:** the counterfactual's recovery did not reproduce on a fresh seed. The
  challenger traded about 1.4 points of decline recall, within noise, for about 10 points of
  review recall, and the margins the owner kept do not allow that trade.

### Where that leaves things

- **Defaults:** policy v3 and guard v1. v4 is kept as `POLICIES[4]`, and guard v2 behind
  `riskpulse models guard --anchored`. Neither is used by default.
- **Consequence:** a champion that drifts in the review band stays in service until a
  challenger also holds decline recall and PR-AUC. **Retraining cannot currently recover
  from this kind of drift** (OI-15).
- **Remedies proven but not adopted:**
  - guard v2 catches thresholds ×2 and ×4, but its false-rollback rate on legitimate
    promotions is untested on fresh data (OI-16);
  - max-margin thresholds remove every score tie, with weekly flag counts within one row
    (OI-17).
- **Possible next steps, not taken:** each needs a new ADR, approval and an unburned seed.
  - include new fraud in training sooner (the training window lags decisions by four
    weeks, OI-18(2));
  - a challenger trained to keep decline recall;
  - adopting guard v2 on its own, after a test with legitimate promotions.

Changing G2b, G3 or G7 until a promotion appears is exactly what the owner ruled out.
