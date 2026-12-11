# ADR-0010: Temporal validation with label maturity

- **Status:** accepted (Phase 2)
- **Date:** 2026-12-11

## Context
A fraud label does not exist when the transaction happens. It arrives with a chargeback
days or weeks later (simulator median 5 days, lognormal; about 19 % of true fraud is never
reported). Friendly fraud adds positive labels that are not fraud at all. A model is
trained at some moment `C` and serves the period after it. Two common evaluation
shortcuts break this:

1. **Random row splits.** Future transactions train the model that is evaluated on the past.
   Shared card and merchant state links train and test rows.
2. **Temporal split with eventual labels.** Training uses labels that did not exist at `C`.
   The most recent fraud patterns look perfectly labelled, though in production they
   would look legitimate.

## Decision
Every experiment is defined by a `TemporalSplit` and a **label cutoff** `C` (training time):

```
day: 0 ...... 7 ............ 28 ...... 35 ...... 42 ............ 56
     burn-in  | train         | valid   | gap     | test          |
                                                  ^ C
```

- **Burn-in** (7 days): rows whose history features are truncated by the start of the
  dataset are not used.
- **Train / validation targets** are labels with `label_ts < C`. Late-reported fraud in
  these windows is a negative, as in a real retrain. Each split reports **label maturity**
  (share of eventual labels already known at `C`).
- **Gap**: the week before `C` is excluded. Its fraud is mostly unreported, and training
  on it would teach that recent fraud is legitimate.
- **Test** is the period after `C`, scored once, against labels that eventually arrive
  (`y_eventual`: what an operator can measure) *and* simulator ground truth (`y_true`:
  diagnostic only).
- Negatives in train are downsampled (20 %, seeded) with inverse-probability weights. The
  weighted loss is then an unbiased estimate of the full-window loss, and training fits
  this machine's memory.
- Hyperparameters, champion choice, calibrator and thresholds are all chosen on
  validation. Test results never feed back into any choice.
- Two **ablations** quantify what the protocol guards against: training on ground-truth
  labels (cost of delay and noise) and a naive random row split (optimism of the shortcut).

## Alternatives considered
- **Rolling-origin (walk-forward) evaluation with several cutoffs.** It gives a better
  variance estimate across time. Deferred to Phase 6 (drift and retraining), where
  repeated retrains are the subject; Phase 2 uses one cutoff plus a card-level bootstrap.
- **Label-delay correction** (survival weighting of recent negatives). This is a real
  technique, but it needs a delay model and complicates the baseline. Revisit if
  label maturity of the training window drops below about 95 % in production retraining.

## Consequences
Measured on the default simulator dataset (reports/phase2/simulator/REPORT.md):
- Train labels are 99.4 % mature at `C` and validation labels 85.2 %. The immature
  validation labels slightly bias the calibrator downwards, and it underpredicts test
  positives by about 9 %. This is a direct, visible consequence of a realistic protocol,
  not a bug. Calibrating on the older part of validation, or applying a maturity
  correction, are the levers.
- The naive random split reports PR-AUC 0.76 against 0.65 under the temporal protocol.
  That is the optimism that would have been published without this ADR. On the real ULB
  data the same gap appears (0.90 against 0.82), so it is not an artefact of the simulator.
- Ground-truth PR-AUC is far higher than eventual-label PR-AUC (about 0.9 against 0.65).
  Unreported fraud that the model catches counts as a false positive, and friendly-fraud
  labels are unpredictable. Operator-visible metrics therefore *understate* detection.
  Dashboards in Phase 5 must say so.
