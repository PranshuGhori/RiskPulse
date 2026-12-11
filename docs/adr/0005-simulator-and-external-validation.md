# ADR-0005: Agent-based simulator, leakage controls, and independent dataset validation

- **Status:** accepted
- **Date:** 2026-12-10

## Context
Streaming fraud features (velocity, geography, device novelty, shared devices) need
transactions that carry entities and timestamps. A synthetic generator, however, can create
*artefacts*: patterns that make the problem look easier than it is. A model that learns them
produces impressive metrics that mean nothing.

## Decision

### 1. Agent-based simulator (primary data source)
Customers, cards, devices, IPs and merchants carry persistent behavioural profiles. Fraud is
generated as **incidents** of five types, each with a distinct signature, plus friendly-fraud
label noise. Merchant breaches feed a stolen-card pool. Labels arrive with a log-normal
delay (median 5 days), and about 10% of fraud is never reported. Configurable drift phases
support the monitoring experiments. See `src/riskpulse/simulator/` and `docs/SIMULATOR.md`.

### 2. Determinism by construction
Every component of every day draws from its own `SeedSequence((seed, phase, day, stream))`.
The same config produces byte-identical Parquet (this is tested). Changing one fraud
scenario leaves legitimate traffic untouched (also tested: 67,617 legitimate transactions
were identical before and after a ring-rate change). Drift experiments therefore compare
like with like.

### 3. Leakage controls (each one is tested)
| Artefact risk | Control |
|---|---|
| Fraud devices and IPs come from their own id counter, so their values would reveal fraud | All device and IP ids pass through a seeded SplitMix64 bijection before output: no collisions, no ordering (correlation < 0.1 is tested) |
| Legitimate customers never change device, so "new device" would mean fraud | Legitimate device churn (0.3% of customers per day) and one-off devices (0.4% of online transactions) |
| Sequential txn ids reveal generation order | Random UUIDv4 from a seeded stream |
| The label is visible in the event | Labels are a separate stream (`txn.labels`). `ground_truth/` holds fraud type and unreported fraud for evaluation only |
| Synthetic IPs collide with real addresses | IPs come from the RFC 3849 documentation prefix `2001:db8::/32` |

### 4. Independent public-dataset validation (Phase 2b)
To show that results aren't simulator artefacts, the same training and evaluation harness
runs on independently produced public datasets. Each one goes through an adapter to
`TransactionEvent`, or to a native-feature table where the entity fields are missing:

| Dataset | Nature | What it validates |
|---|---|---|
| IBM TabFormer credit-card (~24M transactions) | Synthetic, from an independent generator; has user, card, merchant, MCC, time, location | The **full pipeline**: velocity and novelty features computed on data we didn't design |
| IEEE-CIS Fraud Detection (Vesta, ~590k transactions) | **Real** e-commerce data, anonymised features | Model and evaluation level: imbalance handling, calibration, and whether the ranking baseline < GBM < ensemble holds on real data |
| ULB Credit Card Fraud (284,807 transactions, 0.17% fraud) | **Real** card transactions, PCA-anonymised | Evaluation-harness sanity under extreme imbalance |

Rules: datasets are downloaded by the user with their own Kaggle or source credentials,
through a script, and are **never committed or redistributed**. Each dataset's license and
terms of use are recorded in its adapter and verified before use. Checksums go into a
manifest, exactly as for simulator data. Results are reported per dataset, next to the
simulator results, and never pooled.

## Alternatives considered
- *Public data only:* the real datasets lack entities and raw timestamps (they are
  anonymised or PCA-transformed), so the streaming features, which are the substance of the
  system, couldn't be built.
- *PaySim:* a mobile-money simulator, structurally different from card payments. Not used.

## Consequences
The simulator stays the development and benchmarking workhorse. External validation keeps
it honest. If the model ranking or feature importances differ sharply between simulator and
external data, that is a finding to investigate, not something to tune away.
