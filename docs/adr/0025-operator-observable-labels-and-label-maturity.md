# ADR-0025: Operator-observable labels stay primary; label maturity and incomplete labels measured

- **Status:** accepted (decision by the owner, 2026-12-12); the investigation's results are
  appended below
- **Date:** 2026-12-12
- **Resolves:** OI-13 (decision); informs a possible policy v4 (not adopted here)

## Context

On fresh-v3 (ADR-0024), the ensemble's decline FPR on the test window was 1.56× its budget
on eventual labels and 1.06× on ground truth. G7, the threshold-stability gate, had failed
it at 1.51× on the stability window. OI-13 asked the owner which FPR the budgets and G7
should hold: the one an operator can see (labels), or an estimate of the true one.

Two different label effects are mixed in "labels", and they have different remedies:

1. **Immature labels.** G7 reads the stability window (days 49–55) as of the cutoff (day
   63), so its rows are 8–14 days old. Validation (days 35–41), where the thresholds were
   fixed, is 22–28 days old. Fraud whose chargeback is still in flight counts as
   legitimate, more so in the younger window. This is a measurement artefact that the
   operator will see corrected later.
2. **Incomplete labels.** Some fraud is never reported (report probability 0.75–0.9 per
   scenario in the simulator), and friendly fraud labels legitimate purchases. An operator
   never sees this corrected. Among the very highest scores, unreported fraud is a large
   share of what looks legitimate.

## Decision (owner)

1. **Operator-observable metrics remain the primary operational promotion criteria.**
   Budgets, G1–G7 and every promotion or rollback decision use labels as an operator holds
   them at decision time. No promotion decision may depend on simulator ground truth, which
   does not exist in production.
2. **Ground-truth metrics are secondary research diagnostics.** They are reported next to the
   operational numbers wherever they explain them, and never gate anything.
3. **Investigate before changing the policy.** Measure label maturity and incomplete-label
   bias first (this ADR). Any change to G7 or the budgets is a policy v4, by its own ADR,
   applied only to data no run has read.

## Investigation (method fixed before it was run)

`riskpulse train label-audit` (`src/riskpulse/ml/label_audit.py`):

- **Models.** The fresh-v3 candidates (logreg, random forest, HGB, MLP, ensemble) are
  retrained from the run's recorded configurations. Training is deterministic. The rebuild
  must reproduce every candidate's recorded G7 review and decline FPRs exactly, and the
  ensemble's stacker coefficients, or the audit stops. Nothing is re-selected or re-tuned.
- **Windows.** Validation and stability as of the cutoff (what selection saw), and the test
  window on eventual labels. The test window was burned by ADR-0024; opening it again is a
  ledger entry that decides nothing.
- **Label views** of the same rows and decisions:
  - `asof`: labels before the cutoff (what G7 used);
  - `horizon_h`: labels that arrived within *h* days of their transaction, the same label
    age for every row. Only `horizon_7d` is observable at the cutoff for every stability
    row. 14 and 30 days are reported as diagnostics;
  - `eventual`: every label that ever arrives;
  - `truth`: simulator ground truth (diagnostic).
- **Decomposition.** At each level, the rows the operator counts as false positives are
  split into legitimate, fraud labelled later (immature), and fraud never reported.
- **Two G7 comparisons** under each view: the stability FPR against the budget (what G7
  does), and against the validation FPR under the *same* view (label age held equal).
- **Maturity curve.** Share of eventually reported labels known *a* days after the
  transaction, for fraud and friendly-fraud labels separately.

What would change the recommendation:

- If **immaturity** explains most of the G7 excess, an operator-observable fix exists:
  compare the two windows at equal label age. That is a candidate for policy v4.
- If **never-reported fraud** explains it, no operator-observable view removes it. The
  remedy is in the budget definition or the label process (for example, investigating the
  top-scored unlabelled rows), not in G7.

## Results (2026-12-12)

Run: `riskpulse train label-audit data/features/fresh-v3 --report-dir reports/phase6/fresh-v3
--out reports/phase6b/label-audit` (2 min 19 s). All five rebuilt candidates reproduced their
recorded G7 FPRs exactly, and the ensemble its stacker coefficients. Full tables:
[audit report](../../reports/phase6b/label-audit/REPORT.md).

**1. G7's decline excess has three parts.** Ensemble, stability window, decline level, as a
ratio to the 0.1 % budget:

| view | ratio | what changes from the line above |
|---|---:|---|
| as of the cutoff (G7) | 1.51 | |
| eventual labels | 1.30 | immature labels arrive (0.21) |
| ground truth | 0.87 | never-reported fraud removed (0.43) |

Of the ensemble's 839 operator false positives at decline: 483 legitimate (58 %), 121 fraud
labelled after the cutoff (14 %), 235 fraud never reported (28 %). HGB, which passed G7:
1.21 → 1.01 → 0.58, with 53 % of its decline false positives being fraud.

**2. Holding label age equal does not remove the excess.** Against the validation window
under the same view, the ensemble's stability decline FPR is 1.24× (7-day horizon), 1.30×
(14 days), 1.33× (eventual), and 1.13× on ground truth. HGB: 1.20×, 1.26×, 1.30×, 1.01×.
Immaturity inflates G7's as-of number, but most of the remaining operator-visible shift is
not maturity.

**3. It is label completeness that moved, not the model.** The share of true-fraud
transactions that are ever reported was 89.4 % in validation and 80.4 % / 80.5 % in the
stability and test windows. Card testing drives it: reported 86 % in validation against a
configured 75 %, then 74 % and 73 %. Reporting is decided per incident, and validation held
only 67 card-testing cards: 86 % is about two standard errors above 75 %. Card testing scores
high, so its unreported rows land in the decline region. The thresholds were fixed on a week
whose labels were unusually complete, and every later week looks worse to the operator.

**4. Maturity itself is stable across windows.** The median label delay is 4.8–5.5 days;
about 68 % of reported fraud is labelled within 7 days and 91–93 % within 14, in every
window. At the cutoff the stability window was 87 % mature and validation 99 %.

**5. The review level is barely affected** (ensemble 1.14 as of, 1.12 eventual, 1.07 on
truth), because legitimate rows dominate its 1 % budget.

## Consequences

- **No policy change now** (decision 3). Policy v3 and its G7 stay as they are, and the
  retraining controller (ADR-0026) applies them unchanged.
- **Candidates for a policy v4,** recorded for the owner, each operator-observable:
  1. Compare the stability window with validation at equal label age, rather than with the
     nominal budget. This removes the maturity artefact only (finding 2).
  2. Fix thresholds on a window long enough for incident-level label completeness to
     average out, or pool several weeks. Finding 3 is sampling variance in the labels, and
     a single week of 67 card-testing cards is too few.
  3. Operational rather than statistical: route top-scored unlabelled rows to
     investigation, which turns never-reported fraud into labels.
  None is adopted. Any of them needs its own ADR, and must be evaluated only on data no run
  has read.
- **Ground truth stays in reports as a diagnostic,** next to every operator-observable FPR
  it explains, as here.
