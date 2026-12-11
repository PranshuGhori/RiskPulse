# Transaction simulator

The design rationale is in [ADR-0005](adr/0005-simulator-and-external-validation.md), and the
code is in `src/riskpulse/simulator/`.

## Quick start

```bash
make sim-data                                   # 8 weeks, 50k customers -> data/sim/default
make sim-data SIM_CONFIG=configs/simulator/small.yaml
uv run riskpulse sim summary data/sim/default   # volumes, fraud mix, label delay

make up && make bootstrap
uv run riskpulse sim stream -c configs/simulator/default.yaml --speedup 3600   # 1 sim-hour per second
uv run riskpulse sim stream -c configs/simulator/default.yaml --rate 10000     # fixed load
```

## The default dataset (`configs/simulator/default.yaml`, seed 42)

| | |
|---|---|
| Period | 2026-01-05 → 2026-03-01 (56 days) |
| Customers / merchants | 50,000 / 8,000 (25% online-only), 40 cities in 10 countries |
| Transactions | **4,465,717**. 29% online, median amount $35.55 |
| True fraud | **10,421 (0.233%)**: card testing 6,101 · account takeover 1,719 · stolen card (card-present) 1,405 · fraud ring 617 · mimicry 579 |
| Label noise | 526 friendly-fraud disputes (legitimate transactions labelled fraud) |
| Labels | 8,928 chargebacks. Median delay 5.1 days. About 19% of true fraud (2,019 of 10,421) is never reported |
| Fingerprint | `34a90d77382a1bba…` (changed in Phase 2 when labels gained `merchant_id`; transaction counts and fraud mix are unchanged). Regenerating gives the same fingerprint |
| Generation | 21 s, 224 MB peak memory, 209 MB of Parquet (zstd) |

## Generative model

**Customers** have a home location, a spending scale (log-normal), a daily rate
(Gamma, mean 1.6), a personal category mix (Dirichlet around global popularity), an online
propensity, active hours (a peak hour plus spread), 1–2 cards, 1–3 devices, and a home IP.
About 0.4% start a trip each day (15% international) lasting 2–7 days, with a travel IP.
Devices churn (0.3% of customers per day), and 0.4% of online purchases come from a
one-off device.

**A day of legitimate traffic** is generated fully vectorised: Poisson volume times a
day-of-week factor; a time-of-day mixture (85% around the peak hour); a category from the
personal mix; a channel from the category's online share and the customer's propensity; a
popularity-weighted merchant (card-present: in the city where the customer currently is);
and a category log-normal amount times the spending scale.

**Fraud scenarios.** Rates are given per 10,000 customers per day, so prevalence doesn't
change with population size.

| Scenario | Victim | Signature |
|---|---|---|
| `card_testing` | Stolen-pool card (70%) or a random card | 3–12 charges under $5, about 25 s apart, then (80%) 1–3 large cash-out purchases, all from a new device and IP |
| `account_takeover` | A customer weighted by online propensity | New device and IP in a distant city, 2–6 purchases at 3–10× the customer's typical spend |
| `stolen_card_pos` | Stolen-pool card or random | Card-present purchases in another city or country while the real customer keeps shopping at home (impossible travel) |
| `fraud_ring` | Pool or random cards | A few long-lived devices and IPs shared across many unrelated cards, with devices slowly replaced |
| `mimicry` | Random customer | New device, but an IP in the victim's home area, the victim's own categories, active hours and typical amounts. Deliberately hard |
| `friendly_fraud` | Legitimate online purchases | The real cardholder disputes a legitimate purchase. This is label noise only |

**Merchant breaches** capture the cards that shopped at a merchant on a given day (60% of
them). Those cards become usable by fraudsters 1–14 days later, which reproduces the
"common point of purchase" pattern.

**Labels.** One report decision and one label time per incident (log-normal delay, median
5 days, clipped to [6 h, 60 d]). Reporting probability is set per scenario: card testing
is reported least (0.75), since tiny charges often go unnoticed.

## Output layout and the training rule

```
data/sim/<name>/
  manifest.json                         # config, seed, version, git SHA, counts, SHA-256 per file
  entities/{customers,merchants}.parquet
  transactions/date=YYYY-MM-DD/         # the TransactionEvent schema
  labels/date=YYYY-MM-DD/               # the LabelEvent schema (reported only)
  ground_truth/date=YYYY-MM-DD/         # fraud type, incident, reported flag: EVALUATION ONLY
```

> **Training must only use `labels`, and only those whose `label_ts` is at or before the
> training cut-off.** `ground_truth` contains information a bank never has: unreported fraud
> and the fraud type.

## Drift experiments

`configs/simulator/drift.yaml` has the same legitimate traffic as `default.yaml`, with
independent RNG streams, plus:
- weeks 5–6: benign holiday drift (+25% spend, +30% online). Distributions shift but the
  fraud patterns don't;
- week 6 onwards: an attack wave (mimicry ×3, card testing ×2). Harmful drift.

A good monitor (Phase 6) flags the first as data drift *without* a quality alarm, and the
second as a quality regression that triggers retraining.
