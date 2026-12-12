# ADR-0026: Retraining controller, bake guard and automatic rollback

- **Status:** accepted
- **Date:** 2026-12-12
- **Builds on:** ADR-0007 (registry and rollback), ADR-0015 / ADR-0020 (promotion policy v3),
  ADR-0021 (drift), ADR-0023 (Spark extract), ADR-0025 (labels)
- **Resolves:** OI-11 (with ADR-0027), OI-10 (burn-in rule)

## Context

Phase 6 built detection: a reference profile in every card, an online drift monitor and
alert rules. Nothing acted on them. ADR-0007 promised automatic rollback within a bake
period, and the architecture a retraining loop (trigger → extract → train → gates →
register → shadow → promote), but the scorers loaded their models once at start-up, and
the registry had a single writer by assumption.

## Decision

### 1. One decision is one replayable step

`riskpulse retrain step FEATURES --as-of-day D` (`retraining/controller.py`) makes one
decision at day *D* of a feature extract and appends it, with all its evidence, to
`<registry>/controller.jsonl`. It reads only what is observable at *D*: features of earlier
days, and labels that arrived before *D*. So any decision can be replayed exactly, and the
drift experiment (ADR-0027) is just the controller run over a sequence of days.

### 2. Triggers, measured against the serving champion

| trigger | fires when | data |
|---|---|---|
| schedule | ≥ 7 days since the last retraining attempt | none |
| drift | ≥ 2 features with PSI > 0.25, or score PSI > 0.25, against the champion's reference profile | features of [D−7, D), calendar features excluded |
| performance | review recall < 0.90 × reference, or review FPR > 1.25 × reference | cohort [D−14, D−7), labels that arrived within 7 days |
| cooldown | blocks every trigger for 3 days after an attempt | |

- **Performance uses a fixed label age.** ADR-0025 found that comparing windows of
  different label maturity misattributes label arrival to the model. Every row in the
  cohort is at least 7 days old at *D*, and the reference is the same measurement on the
  champion's validation window, frozen into its card at training
  (`monitoring_reference`). These are operator-observable labels (ADR-0025 decision 1).
- **Strategies** choose which triggers act: `static` (none), `scheduled` (schedule only),
  `triggered` (drift or performance). With no compatible champion, any strategy
  bootstraps.
- **Thresholds** were fixed here before the experiment and are not tuned on its results.
  PSI 0.25 is ADR-0021's "significant" band. 10 % relative recall is the architecture's
  figure. 1.25× is G7's tolerance.

### 3. Training and the decision reuse the recorded path

- **Layout.** A rolling policy-v3 layout anchored at *D*:
  - stability window [D−14, D−7);
  - validation [D−28, D−21);
  - training: the 28 days before validation;
  - labels as of *D*.
  At *D* = 63 with a 7-day burn-in this reproduces `TemporalSplit.policy_v3()` exactly (a
  test checks it).
- **Burn-in (OI-10): 35 days.** No training row precedes day 35. The fresh-v3 drift report
  shows every feature's PSI below 0.03 from day 28 onward, after the 30-day merchant
  window and the label delay fill. One week is added as margin. The first possible
  decision day is therefore 91.
- **Training and selection.** `train_candidates` is the same selection, fitting and
  calibration a full run uses; the controller trains `logreg` and `hgb` by default, plus
  `hgb_t0` for degraded mode. `decide_promotion` is the same policy v3 decision: first
  selection, then the challenge against the incumbent with G1–G7. **Policy v3 is
  unchanged** (ADR-0025 decision 3).
- **Shadow check.** The selected challenger and the champion score day *D*−1 and must pass
  the paired canary (§4). Otherwise there is no promotion.
- **Promotion is conditional:** only if the champion is still the one it was judged
  against.

### 4. Paired canary, bake and automatic rollback

**The guardrail is paired, not profile-based.** The new champion and the champion it
replaced score the **same rows**:
- the bake guard re-scores, on the features the scorer recorded in `txn.scored`, with the
  previous champion.

Their review and decline flag rates must agree within [0.5, 2.0]. A fixed reference
profile would mistake benign drift (which moves both models alike) for a fault.

- **Scope: gross faults only.** The band is meant to catch a wrong bundle, permuted
  features, broken thresholds or a broken engine. It is not a quality gate: G1–G7 judge
  quality before promotion.
- **Parameters:**
  - a verdict needs ≥ 50,000 paired rows;
  - checks run every 10,000 rows;
  - a bake passes at 200,000 rows;
  - any non-finite score breaches at once;
  - a continuity term (+0.5) keeps the ratio defined at zero flags.
- **Bake state lives in the registry.** Promoting a champion opens a bake: the new
  bundle, the one it replaced, status `baking`. The guard moves it to `passed`
  (`close_bake`) or `rolled_back`. A rollback never opens a bake, so the guard cannot
  roll back a rollback.
- **The guard** (`riskpulse models guard`) is one process per registry:
  - it consumes `txn.scored` in its own consumer group;
  - it keeps only the baking champion's non-degraded rows.

  On a breach it calls `rollback(expected_champion=<the bundle it watched>)`. If an
  operator or the controller moved the pointer in the meantime, the rollback is refused
  rather than undoing their change.

### 5. Registry: several writers, safe rollback

- **Locking.** Every read-modify-write of `registry.json` holds an exclusive `flock`. The
  atomic `os.replace` already prevented torn files; the lock prevents lost updates
  between the controller, the guard and an operator.
- **Conditional moves.** `promote` and `rollback` accept `expected_champion` and raise
  `RegistryConflictError` (writing nothing) if the champion moved.
- **Rollback refuses an incompatible target.** A previous champion built for another
  feature spec cannot be loaded by the scorers. Before this ADR, rolling back across the
  spec-v3 migration would have pointed serving at a model that every scorer refuses. Now
  the pointer is left alone and the error is raised, for a person to resolve.

### 6. Scorers follow the pointer

`ScoringWorker.maybe_reload()` runs between batches, never inside one:
- **Polling:** every `--reload-every` seconds (default 2), it reads the pointer.
- **Load before swap:** on a change it loads and self-checks the new champion and degraded
  model before swapping them in, so a batch is always scored by one pair. The drift
  monitor restarts with the new champion's reference profile.
- **Failed loads:** a pointer that fails to load (integrity, spec, native self-check) is
  logged and counted (`riskpulse_scorer_model_reloads_total{outcome="failed"}`), and the
  old pair keeps serving. It is not retried until the pointer moves again.

Rollback therefore takes effect within the reload interval plus one load, with no restart
(ADR-0007's "within seconds").

## Alternatives considered

- **Guard inside each scorer.** Rejected: with several scorers, several processes would
  race to roll back. One guard per registry, plus conditional moves, gives exactly one
  writer per decision.
- **Rollback on the reference profile's flag rates** (ADR-0021's 0.8–1.25 alert band).
  Rejected as an automatic action: benign drift moves it (ADR-0027 tests this). It stays an
  alert for a person.
- **A shadow stage on live traffic before promotion.** Deferred: the offline shadow check
  on day *D*−1, plus the bake, cover the same faults without a second live scoring path.
  It remains the right step when serving costs make a bad bake expensive.
- **A tighter band.** It would catch smaller faults but would also roll back legitimate
  model changes. The experiment measures both sides of this trade-off with the band fixed
  in advance.

## Consequences

- Model changes are automatic but auditable: `controller.jsonl` holds every decision with
  its trigger evidence, gates and shadow verdict. `registry.json` holds every pointer move
  and bake outcome.
- **The v3 layout lags.** A model trained at *D* learns nothing newer than *D*−28. This is
  a direct cost of label maturity and the stability window, and ADR-0027 measures it.
- The guard catches gross faults within the first check points after 50,000 rows. Subtle
  regressions are left to the pre-promotion gates and to the performance trigger, once
  labels mature.
