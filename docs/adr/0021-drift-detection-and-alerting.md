# ADR-0021: Drift detection against a frozen reference, and the alerting policy

- **Status:** accepted
- **Date:** 2026-12-11 (Phase 6). Written before any drift alert fired on any data.
- **Relates to:** [ADR-0010](0010-temporal-validation-and-label-maturity.md) (burned windows),
  [ADR-0020](0020-promotion-policy-v3-latency-and-threshold-stability.md) (G7, whose 1.25
  factor is reused), [ADR-0022](0022-feature-spec-v3-stationary-card-history.md) (the first
  decision made from this tooling).

## Context
Thresholds are fixed at training time and stay frozen until the next retrain (ADR-0012,
ADR-0018). On the Phase 4 test window, the ensemble's review threshold realised 1.18 % FPR
against a 1 % budget, and the cause was input drift (`card_age_days`, OI-6). Nothing in the
platform measured drift, so nothing could have warned before the labels arrived, which in
this domain is weeks later.

Labels are slow. Inputs, scores and decisions are available at once. So the monitor
compares what the champion sees and does now with what it saw and did on the window its
thresholds were set on.

## Decision

### 1. The reference is frozen with the model
At registration, `train baselines` fits a **reference profile** on the validation window
(the window the thresholds were chosen on). It stores the profile in the bundle's model
card under `reference_profile` (`riskpulse.monitoring.drift`). The profile holds:

- **Per-feature bins and reference shares.**
  - Numeric features: deciles of the reference, with duplicate edges merged. Every point mass
    (≥ 10 % of rows on one value) gets a bin of its own, plus one bin for NaN. Without the
    separate bin, a capped count at its cap for 98 % of rows would share a bin with every
    value below the cap and hide any shift there. A test pins this.
  - Binary features: {0, 1}.
  - `mcc`: the 20 most frequent reference values plus "other". An unseen category counts as
    drift.
- **Score bins**, built the same way on the calibrated probability.
- **Flag rates.** These are the shares of reference rows the decision policy flags at
  review-or-above and at decline, escalation rules included.

Serving never refits its reference. A bundle registered before this ADR has no profile, and
the scorer then runs without the monitor and logs `drift_profile_missing`. A profile from
another feature spec is refused.

### 2. Statistics
- **PSI** over the frozen bins, with shares floored at 1e-4 so an empty bin stays finite.
  The bands are the conventional ones and are fixed here: < 0.1 stable, 0.1–0.25 moderate,
  > 0.25 significant. At a 50k-row window with 11 bins, sampling noise alone gives an
  expected PSI of about 0.0002, so the bands are far above noise.
- **KS**, the two-sample statistic on raw values, offline only. It needs the reference rows,
  and a model card stores bins, not rows.
- **Decision rate.** This is the live share flagged at each level divided by the reference
  share. The alert band is **[0.8, 1.25]**. 1.25 is G7's factor (ADR-0020), and 0.8 is its
  reciprocal. A collapse in the review rate means missed fraud, so it is not good news.
- **Calendar features.** `hour_*` and `dow_*` are periodic. Over a window shorter than their
  period, PSI measures the window, not drift: the default dataset shows PSI 6–8 for
  `dow_sin`/`dow_cos` on any single day. The online monitor excludes them. The offline report
  excludes them from its flagged list when any window is shorter than a week.

### 3. Online monitor
The scorer feeds every non-degraded batch to a `DriftWindow`, a ring buffer of each row's
bin index over the last **50,000** champion rows (`--drift-window`, 0 turns it off).

The monitor is kept **off the latency path**:
- on the scoring path, the scorer only keeps a reference to the batch's arrays (0.29 µs p50);
- the window is updated after the batch's outputs are acknowledged and its offsets committed,
  once at least 256 rows or 1 s have accumulated (about 1 µs per row), with one `bincount`
  across all columns;
- the gauges are recomputed at most every 5 s.

A first version updated the window inline and cost 118 µs on a one-row batch, about 30 % of
the single-transaction pipeline p50. It was rejected
([BENCHMARKS](../BENCHMARKS.md#phase-6)). The gauges:

| Metric | Labels | Meaning |
|---|---|---|
| `riskpulse_drift_psi` | `feature` (or `score`) | PSI of the window vs the card's profile |
| `riskpulse_drift_flag_rate` | `level` = review, decline | live share flagged |
| `riskpulse_drift_flag_rate_reference` | `level` | the card's share |
| `riskpulse_drift_window_rows` | | rows in the window (0: no profile) |

Degraded-mode rows are excluded. Their T1/T2 columns are defaults, not observations, so they
would read as drift and would hide the real cause, Redis.

### 4. Alerting policy
The rules are in [`infra/prometheus/rules/drift.yml`](../../infra/prometheus/rules/drift.yml)
and are tested by `make alerts-test` (promtool). Every rule also requires a full window
(≥ 10,000 rows), so start-up and the minutes after a model swap never alert.

| Alert | Condition | For | Severity |
|---|---|---|---|
| `RiskPulseFeatureDriftSignificant` | any feature PSI > 0.25 | 15 m | page |
| `RiskPulseFeatureDriftModerate` | any feature PSI > 0.1 | 30 m | ticket |
| `RiskPulseScoreDrift` | score PSI > 0.1 | 30 m | ticket |
| `RiskPulseDecisionRateShift` | flag-rate ratio outside [0.8, 1.25] | 30 m | page |

The decision-rate alert pages, and input-only drift opens a ticket unless it is significant,
because the decision rate is what the business budget is written in. Drifted inputs that
leave the flag rate unchanged are worth a look, not a 3 a.m. call. No Alertmanager is
deployed: alerts are visible in Prometheus and in Grafana's drift row. Routing them is a
deployment decision.

### 5. Offline report
`riskpulse monitor drift FEATURES --days a:b (--reference c:d | --bundle ID) [--by N]` reports
PSI, severity and KS per feature and window, and lists the features flagged. It reads **only**
the days named and records them. The caller decides which days may be looked at, and a
burned test window may not (ADR-0010). `load_split` refuses a backfill built under another
feature spec, because columns are read by name and an older backfill would otherwise load as
the current spec minus whatever was removed.

## Consequences
- The 1.18 % FPR overrun on the Phase 4 test window shows up in this design in two places,
  both before labels arrive: in the decision-rate ratio, and in the drift of the feature that
  caused it.
- The monitor's post-commit work is visible as `riskpulse_scorer_stage_seconds{stage="drift"}`.
  Its costs are measured in [BENCHMARKS](../BENCHMARKS.md#phase-6).
- During idle periods with no new batches, buffered rows wait for the next batch. The window
  never misses rows, but the gauges can lag by up to one flush interval after traffic
  resumes.
- The simulator at start-up is a cold system: velocity and history features fill up over
  the first days. The monitor correctly reports this as drift for the first part of any
  fresh stream, including `make demo` (whose stream starts at simulated day 0). This is a
  property of the data, not a false alarm, and it is documented rather than suppressed.
- Retraining on drift (the controller, with automatic rollback) is a separate decision: open
  issue OI-11, Phase 6b. This ADR only detects drift and raises alerts.

## Alternatives considered
- **Refit the reference on a trailing window.** This adapts to slow drift, which is exactly
  what must be detected. Rejected.
- **KS online.** It needs the reference sample in the scorer and a sorted window per feature.
  PSI on fixed bins is O(1) per row and needs only counts. KS stays offline.
- **Equal-width bins.** These are dominated by outliers in heavy-tailed amounts and counts.
  Quantile bins with point-mass separation put the resolution where the reference mass is.
- **Monitoring degraded rows too.** Their T1/T2 values are constants, so mixing them in would
  turn a Redis outage into "drift". The breaker and the degraded counter already cover that.
