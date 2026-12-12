# ADR-0030: Independent validation of policy v4 and guard v2 (pre-registration)

- **Status:** Accepted (pre-registration, 2026-12-12). Results are appended below the
  hashed text.
- **Phase:** 8
- **Builds on:**
  - ADR-0027 (the drift experiment's design);
  - ADR-0028 (policy v4 `4-e6d416b55a` and guard v2, and their evaluation plan).
- **Owner's decision (2026-12-12):**
  - "Approve policy v4 for a fresh pre-registered experiment, retaining the existing
    false-positive budgets and stability requirements."
  - "Only adopt it as the default if independent validation supports the change."

## What is tested

**The candidate:** policy v4 for promotion decisions, and guard v2 for bakes:
- the card-anchored canary, `AnchoredConfig()`: band [0.8, 1.25], z 2.5758;
- the paired band [0.5, 2.0], kept.

**Kept exactly:**
- the FPR budgets (review 1 %, decline 0.1 %);
- the stability gate G7 (≤ 1.25 × budget);
- every other v3 gate;
- the controller, its layout, triggers and schedule (ADR-0026);
- the controller's shadow stage, which stays guard v1's paired check: `controller.py` is
  hash-locked by ADR-0027.

**The reference:** policy v3 with guard v1 runs on the same data. It is reported next to the
candidate and is not an adoption criterion.

## Data

New arms, `configs/simulator/exp8-control.yaml` and `exp8-drift.yaml`:
- identical to ADR-0027's arms except the name and the seed;
- **seed 20261214**, never generated before this ADR was hashed.

Same schedule:
- bootstrap at day 91;
- decisions every 7 days from 98 to 154;
- benign holiday drift on days 98–111 and mimicry from day 112, on the drift arm;
- strategies `static`, `scheduled` and `triggered`;
- bakes on the first 3 days after a promotion.

Labels:
- every comparison uses **eventual labels** (operator view, ADR-0025);
- ground truth is reported as a diagnostic only.

## Adoption criteria: all four must hold for v4 and guard v2 to become the defaults

**A1, recovery.**
- **Scope:** drift arm, `scheduled` strategy, under v4.
- **Test:** in week 154–160, the serving champion catches significantly more mimicry fraud
  at the review level than the bootstrap champion (the `static` strategy's) on the same rows.
- **Method:** exact two-sided McNemar test on mimicry positives (eventual labels), α 0.05,
  with more caught by the serving champion.
- **Fails if** the serving champion *is* the bootstrap champion.

**A2, no harmful promotion.**

Every v4 promotion that survives its bake, in either arm and any strategy, is compared with
the champion it replaced. The comparison covers the same rows, from the decision day *D* to
day 161. The promotion is **harmful** if any of these holds:
1. it catches significantly fewer positives at the review level (exact two-sided McNemar,
   α 0.05);
2. the same at the decline level;
3. its realised review FPR exceeds 1.25 % or its decline FPR exceeds 0.125 % over those
   days: the G7 tolerance, on operator labels.

A2 holds if no promotion is harmful.

**A3, no false rollbacks.**
- **Test:** no guard-v2 bake rolls back a controller promotion that would not have been
  harmful.
- **What "harmful" means here:** A2's test (1)–(3), applied to the rolled-back model against
  the champion it would have replaced, from *D* to day 161.

**A4, under-flagging is caught.**
- **Faults:** ADR-0027's set, applied to the control arm's v4 bootstrap champion and baked
  under guard v2 on days 105–107.
- **Anchors:** the base card's validation flag rates.
- **Requirement:** permuted features and thresholds ×0.25 and **×4** each breach and are
  rolled back within the 200,000-row bake.
- **Reported, no prediction:** ×0.5, ×0.8, ×1.25 and ×2. They may change no flags at all.

## Decision rule

- **If A1–A4 all hold:**
  - `POLICY` becomes v4, and `riskpulse models guard` defaults to guard v2, by a code change
    that cites this ADR;
  - v2 and v3 stay in `POLICIES` for replay.
- **If any criterion fails:**
  - v3 and guard v1 stay the defaults;
  - v4 stays available, but not as the default;
  - the failure is reported with its evidence.

Any fix is a v5, tested on another seed. Nothing is re-run here with changed parameters.

## Also reported (not criteria)

- v3 with guard v1 on the same data, by the same measures;
- the bootstrap champion's identity across strategies (ADR-0027 H1);
- trigger firings;
- G7 blocks and G8 tie shares;
- every bake's ratios and intervals;
- weekly metrics per strategy;
- wall time.

## What will not be done

- Parameters will not change after data exists: no policy constants, gates, anchors, bands,
  schedule or seed.
- A failed criterion is reported as such.
- The seed is burned once it is generated. The evaluation ledger records each arm before
  the run reads any of its labels.

## Hashed before generation

[`reports/phase8/preregistration-0030.sha256`](../../reports/phase8/preregistration-0030.sha256)
holds the hashes of:
- this text, up to the end of this section;
- both arm configs;
- the run's code: `v4_validation.py`, and the ADR-0027 modules it reuses;
- the policy, decision, metric, canary and anchored-guard code it depends on.

The hashes were recorded before `make v4-validation` generated any data.

## Results

Appended after the run, below.

---

*Everything above this line is the pre-registered text, byte for byte: its first 5268 bytes
hash to the value in `reports/phase8/preregistration-0030.sha256` (`make verify-records`).
Everything below was appended after the run.*

### Run of 2026-12-12

- **Command:** `make v4-validation`.
- **Wall time:** 3,587 s. No other workload ran.
- **Report:** [`reports/phase8/v4-validation/`](../../reports/phase8/v4-validation/REPORT.md),
  with the per-decision gate values and every weekly metric in `results.json`. Registries are
  under `models/exp8/20261212T155615Z/` (not committed).
- **Ledger:** both arms were recorded as burned before their labels were read: control at
  16:05:26Z, drift at 16:33:12Z, both `already_burned: false`, seed 20261214.

### Decision: **v4 and guard v2 are not adopted.** Policy v3 and guard v1 stay the defaults.

| criterion | result |
|---|---|
| A1 recovery | **fails.** v4 promoted nothing on the drift arm. Week 154–160 was served by the bootstrap champion, so there was nothing to compare |
| A2 no harmful promotion | holds, **vacuously**: there were zero promotions, in either arm, under any strategy |
| A3 no false rollback | holds, **vacuously**: there were no promotions to roll back |
| A4 under-flagging caught | **holds**: permuted, ×0.25 and ×4 breached and rolled back to base |

### Why v4 did not recover

The drift is real and harmful.
- **Mimicry review recall** of the bootstrap champion: 0.03–0.07 in every week from 112 on.
- **Overall review recall** fell from 0.90–0.94 (weeks 91–105) to 0.76–0.87 (weeks
  119–154).

**What v4 changed worked:**
- **Day 147,** the first decision whose training window contains mimicry (OI-18(2)). The
  `scheduled` HGB challenger **passed G1 through the review route**: review recall +0.098,
  97.5 % interval [+0.072, +0.124]. At the decline level it was −0.014 [−0.029, +0.033].
- **Under v3,** the same challenger failed G1, as at ADR-0027's decision 154.

**What blocked it** were non-inferiority gates, each missed by about half a point:

| gate | p05 | margin | status |
|---|---|---|---|
| G2b, decline non-inferiority (new in v4) | −0.0250 | −0.02 | failed |
| G3, PR-AUC non-inferiority (already in v3) | −0.0253 | −0.02 | failed |
| G4, G7 | | | passed (decline ratio 1.01) |

Without G2b, G3 would still have blocked it.

**The other decisions:**
- **Day 154:** G7 blocked every candidate ("no candidate passed the serving gates"). The
  `triggered` strategy reached the same decisions at 133–154.

So the replay's recovery on ADR-0027's seed (ADR-0028) did not reproduce on a fresh seed.
On this seed the challenger traded about 1.4 points of decline recall, within noise, for
about 10 points of review recall. The non-inferiority margins kept by the owner did not
allow that trade.

**What is not done:** changing G2b, G3 or G7 to obtain a promotion is exactly what the owner
ruled out. Any further change is a v5 on another seed (decision rule).

### Guard v2 and threshold placement on fresh data

**Faults** (control arm, v4 bootstrap champion, days 105–107):

| fault | guard v2 | guard v1 |
|---|---|---|
| permuted, ×0.25 | breach at 50k rows | breach at 50k rows |
| ×0.5 | breach at 50k | passed |
| ×0.8, ×1.25 | passed (no flag changes: ratios 1.00) | passed |
| **×2** | **breach at 160k** (review anchored 0.708 [0.631, 0.795]) | passed |
| **×4** | **breach at 50k** (0.631 [0.509, 0.781]) | passed |

- **Faults:** guard v2 caught every fault that changed flags, guard v1 none of the
  under-flagging ones. On this seed ×4 was caught with margin (upper bound 0.78), unlike
  the replay's 0.799.
- **False rollbacks:** guard v2's rate on legitimate promotions **remains untested on fresh
  data**, because nothing was promoted. Its only evidence is the replay's 19 bakes on burned
  data. That is one reason the decision rule's bundling is kept, and guard v2 stays opt-in
  (`riskpulse models guard --anchored`).
- **Threshold placement:** v4's bootstrap (`37e567eb53f03b37`) and v3's (`803ca09d3fb329b8`)
  are the same model with differently placed thresholds. On the following 10 weeks, each
  weekly count differed by at most one row at either level:
  - review catches identical;
  - review false positives, decline catches and decline false positives within ±1.

  The decisions are effectively the same.

### Bootstrap identity

- **Within a configuration,** each arm's three strategies share one bootstrap champion
  (ADR-0027 H1 holds). The arms also share it, because they are identical before day 98.
- **Across configurations,** the bundle IDs differ, because v4's thresholds differ.

### What follows

- **OI-15 stays open.** Evidence now: recovery is blocked by the kept non-inferiority margins
  (G2b, G3) and by G7, not by G1.
- **Possible next steps** (not taken; each needs its own ADR, owner approval, and an unburned
  seed):
  - training-window lag: earlier inclusion of new fraud (OI-18(2));
  - a challenger trained to keep decline recall;
  - guard v2 adopted on its own, after a test that includes legitimate promotions.
- **OI-16 and OI-17:** their v4 remedies work as measured (guard v2 caught ×2/×4; max-margin
  thresholds removed every tie with negligible effect on decisions), but are not defaults.
  They stay open as "remedy proven, not adopted".
