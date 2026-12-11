# ADR-0013: Independent validation on public datasets

- **Status:** accepted (Phase 2b; ULB run, TabFormer and IEEE-CIS adapters ready)
- **Date:** 2026-12-11

## Context
A model tuned on data we generated can learn our own assumptions back. ADR-0005
committed to independent validation. The three candidate datasets validate different
things and carry different licences.

| Dataset | What it is | Has entity ids | Access |
|---|---|---|---|
| ULB credit card (2013) | 284,807 real European card txns, 492 frauds, PCA features | no | OpenML (automatic) |
| IBM TabFormer | 24 M synthetic card txns generated independently by IBM | user, card, merchant | manual download |
| IEEE-CIS (Vesta) | 590 k real e-commerce txns | partial (card fields) | Kaggle; rules must be accepted |

## Decision
- **Registry** (`riskpulse.external.registry`): source, licence, citation, files, and
  for automatic downloads a pinned SHA-256 that is verified on every use. Data lives
  under `data/external/<name>/` (gitignored) and is never committed or redistributed.
- **ULB** validates the *modelling and evaluation stack* (time-ordered 60/20/20 split,
  calibration cross-fit, thresholds fixed on validation, bootstrap CIs). It has no ids,
  so it cannot exercise the feature engine. The report says so.
- **TabFormer / IEEE-CIS** adapters convert to the *canonical simulator layout*, after which
  the unchanged backfill and experiment run. Every assumption is explicit and recorded in
  the manifest:
  - **Label timing**: `label_ts = event_ts + 30 days` (assumed, configurable), since the
    sources have only a fraud flag.
  - **Missing fields** (coordinates, device, IP, MCC) become neutral values, and the
    features they degrade are listed in the manifest.
  - **Card key for IEEE-CIS** is reconstructed from card1/2/3/5 + addr1, an approximation.
  - **Ids** are UUIDv5 over (dataset, source key), so the conversion is reproducible.
- Datasets that need an account (Kaggle) or a manual download are **not fetched by
  tooling**. The user downloads them under their terms. The CLI then verifies and adapts.
- Adapters are tested in CI on **synthetic fixtures in each source's column format**,
  so CI needs no downloads or credentials.

## Alternatives considered
- **Committing small samples of the real datasets as fixtures.** Simpler tests, but it
  redistributes data whose licence may not allow it. Rejected.
- **Using the Kaggle API from tooling.** Convenient, but it puts the user's credentials in
  the pipeline. It also accepts no terms on the user's behalf: the user must accept them
  on Kaggle anyway. Rejected; the user does the download.

## Consequences
- Measured on ULB (reports/phase2b/ulb/REPORT.md): HGB PR-AUC 0.818 [0.733, 0.904],
  RF 0.794, LR 0.684, isolation forest 0.040. The model-family ranking matches the
  simulator. Time-blind split: 0.904, the same direction of optimism as on the simulator.
- TabFormer and IEEE-CIS results will be added once the data is downloaded. The commands
  are `riskpulse external prepare <name>` then `riskpulse external run <name>`.
