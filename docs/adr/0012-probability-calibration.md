# ADR-0012: Probability calibration

- **Status:** accepted (Phase 2)
- **Date:** 2026-12-11

## Context
Scores are used as probabilities. Thresholds are set per FPR target, expected fraud
losses are sums of probabilities, and Phase 6 compares models and drift in probability
space. Several sources break calibration: negative downsampling (if unweighted),
class weights, non-probabilistic scorers (rules, isolation forest), and drift between the
training window and now.

## Decision
- Every deployed model is a `Scorer` = model + calibrator + thresholds. The calibrator is
  part of the versioned bundle.
- The calibrator is fitted on the **validation window** (later than training, labels as of
  the cutoff).
- The method is chosen among `none` (only for probabilistic scores), **Platt** (logistic on
  the logit of the score, unpenalised) and **isotonic**, by **2-fold temporal cross-fit**
  log loss: fit on the earlier half of validation and evaluate on the later half, then
  swap. The fit-to-evaluation direction always crosses time, as it will in production.
- A calibration window with a single class is an explicit error, not a silent identity
  mapping.
- Thresholds for each target FPR are set on *calibrated* validation scores, after
  calibration.

## Alternatives considered
- **Always isotonic.** It is flexible, but with a few hundred validation positives its
  steps create ties that cost ranking quality (visible in the report's raw-score PR-AUC
  column) and overfit.
- **Always Platt.** It is robust, but underfits when a model's miscalibration is not
  sigmoid-shaped (tree ensembles at the high-score tail).
- **Calibrating on the training set (CalibratedClassifierCV-style).** That would be
  in-period calibration. It would hide drift between training and deployment, which is
  exactly what the validation window exists to absorb.

## Consequences
- Measured on the simulator: ECE ≤ 0.0004 for every supervised model. Calibration in the
  large underpredicts by about 9 % because validation labels are 85 % mature at the
  cutoff (ADR-0010). The calibrator faithfully learns the label rate it can see.
- On ULB, Platt was selected for every supervised model and test ECE is ≤ 0.0003.
- Isotonic was chosen for several simulator models. The raw-score against calibrated
  PR-AUC comparison in the report bounds what that choice cost.
- Measured cost of isotonic ties: HGB test PR-AUC is 0.663 on raw scores and 0.648 after
  isotonic calibration. Log-loss cross-fit does not see ranking loss. If this recurs, the
  selection criterion should prefer Platt unless isotonic improves log loss by more than
  the cross-fit noise.
