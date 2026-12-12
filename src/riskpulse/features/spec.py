"""The feature specification: the single source of truth for every model input.

Every consumer (offline backfill, online scorer, C++ engine, models) uses this layout. The
``FEATURE_SPEC_VERSION`` is a content hash of the feature list *and* every semantic
parameter (windows, bucket sizes, staleness, smoothing). Changing any of them changes the
version, and a model trained on one version is refused by a scorer running another
(ADR-0007).

Point-in-time semantics (ADR-0009)
----------------------------------
For a transaction ``e`` at event time ``t``:

* **T0** uses only ``e`` itself.
* **T1** (card scope) uses the card's events that come strictly *before* ``e`` in canonical
  stream order ``(event_ts, txn_id)``. That is exactly the state the online scorer holds
  when ``e`` arrives, because Kafka orders each card's events within one partition.
* **T2** (cross-entity: device, IP, merchant, card long windows, labels) is read from the
  latest **snapshot** that is at least ``T2_LAG`` old. Snapshots are cut on a fixed
  event-time grid of ``T2_PERIOD``: snapshot ``B`` (a multiple of the period) contains every
  event and label with timestamp ``< B``. A transaction at ``t`` reads snapshot
  ``B(t) = floor((t - T2_LAG) / T2_PERIOD) * T2_PERIOD``, and its windows are anchored at
  ``r = B(t) - 1``, so T2 uses events with ``ts <= r``. Staleness therefore lies in
  ``(T2_LAG, T2_LAG + T2_PERIOD]``. This is exactly what the online path serves: the
  stream aggregator publishes each snapshot once its event-time watermark passes ``B``, and
  the scorer reads the version for ``B(t)`` (ADR-0016). Training with the same lag means
  the model never relies on fresher T2 values than serving can deliver.

Windowed counts use **time buckets**. A window of ``k`` buckets of width ``B`` covers the
events whose bucket ``floor(ts / B)`` lies in ``(floor(r / B) - k, floor(r / B)]``. Online
(Redis hashes of bucket -> count) and offline implementations share this definition exactly,
so bucket-edge approximation is the *same* approximation on both sides.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Literal


class Tier(StrEnum):
    T0 = "T0"  # request-only
    T1 = "T1"  # card state, synchronous, exact as of the previous event
    T2 = "T2"  # cross-entity aggregates, read from a lagged snapshot


Kind = Literal["numeric", "binary", "categorical"]


@dataclass(frozen=True, slots=True)
class Feature:
    name: str
    tier: Tier
    kind: Kind
    default: float  # value when there is no history to compute from
    description: str


@dataclass(frozen=True, slots=True)
class FeatureParams:
    """Every semantic constant. All of them are part of the spec version."""

    # T2 snapshot grid (ADR-0016): staleness in (lag, lag + period] = (5 s, 10 s], inside
    # the 10 s T2 freshness SLO (ADR-0008).
    t2_lag_ms: int = 5_000
    t2_period_ms: int = 5_000
    small_amount_cents: int = 500  # "probe" charges used by card testers
    min_history_for_stats: int = 3  # z-score / hour deviation need this many prior txns
    recent_merchants_cap: int = 32  # bounded LRU sets keep online state O(1) per card
    recent_devices_cap: int = 8
    recent_countries_cap: int = 8
    distinct_merchants_window_ms: int = 3_600_000
    distinct_merchants_cap: int = 64
    entity_distinct_window_ms: int = 86_400_000  # devices / IPs: distinct cards in 24 h
    chargeback_prior_rate: float = 0.002  # smoothing prior for merchant chargeback ratio
    chargeback_prior_strength: float = 500.0
    speed_min_hours: float = 1.0 / 60.0  # floor on elapsed time for implied speed
    first_txn_gap_s: float = 30 * 86_400.0  # "time since last" for a card's first txn
    # (bucket width ms, number of buckets)
    w_card_10m: tuple[int, int] = (60_000, 10)
    w_card_1h: tuple[int, int] = (300_000, 12)
    w_card_24h: tuple[int, int] = (3_600_000, 24)
    w_card_7d: tuple[int, int] = (86_400_000, 7)
    w_merchant_1h: tuple[int, int] = (300_000, 12)
    w_merchant_30d: tuple[int, int] = (86_400_000, 30)


PARAMS = FeatureParams()


def t2_snapshot(ts_ms: int, p: FeatureParams = PARAMS) -> int:
    """The snapshot boundary ``B(t)`` a transaction at ``ts_ms`` reads (see module doc)."""
    return ((ts_ms - p.t2_lag_ms) // p.t2_period_ms) * p.t2_period_ms


def t2_ref(ts_ms: int, p: FeatureParams = PARAMS) -> int:
    """Anchor ``r = B(t) - 1``: T2 sees events and labels with timestamp ``<= r``."""
    return t2_snapshot(ts_ms, p) - 1


T0, T1, T2 = Tier.T0, Tier.T1, Tier.T2

FEATURES: tuple[Feature, ...] = (
    # ---- T0: the transaction itself
    Feature("log_amount", T0, "numeric", 0.0, "log1p(amount in dollars)"),
    Feature("hour_sin", T0, "numeric", 0.0, "sin of UTC hour-of-day angle"),
    Feature("hour_cos", T0, "numeric", 1.0, "cos of UTC hour-of-day angle"),
    Feature("dow_sin", T0, "numeric", 0.0, "sin of day-of-week angle"),
    Feature("dow_cos", T0, "numeric", 1.0, "cos of day-of-week angle"),
    Feature("is_ecom", T0, "binary", 0.0, "card not present"),
    Feature("is_cross_border", T0, "binary", 0.0, "issuer country != merchant country"),
    Feature("mcc", T0, "categorical", 0.0, "merchant category code"),
    # ---- T1: card history strictly before this transaction. Spec v3 (ADR-0022) removed
    # card_age_days and card_log_txn_count: both measured time since observation began, so
    # they drift for the life of any dataset (and of any deployment) with no stable version.
    Feature("is_first_card_txn", T1, "binary", 1.0, "no prior transaction on card"),
    Feature(
        "log_secs_since_last",
        T1,
        "numeric",
        math.log1p(PARAMS.first_txn_gap_s),
        "log1p(seconds since previous txn)",
    ),
    Feature("card_count_10m", T1, "numeric", 0.0, "prior txns, 10 x 1 min buckets"),
    Feature("card_count_1h", T1, "numeric", 0.0, "prior txns, 12 x 5 min buckets"),
    Feature("card_count_24h", T1, "numeric", 0.0, "prior txns, 24 x 1 h buckets"),
    Feature("card_log_amount_1h", T1, "numeric", 0.0, "log1p(prior spend $, 1 h buckets)"),
    Feature("card_log_amount_24h", T1, "numeric", 0.0, "log1p(prior spend $, 24 h buckets)"),
    Feature("card_small_count_10m", T1, "numeric", 0.0, "prior sub-$5 txns, 10 min"),
    Feature("card_distinct_merchants_1h", T1, "numeric", 0.0, "distinct merchants, exact 1 h"),
    Feature("amount_zscore", T1, "numeric", 0.0, "log-amount z vs card running mean/var"),
    Feature("hour_deviation", T1, "numeric", 0.0, "circular hours from card's mean hour"),
    Feature("log_km_from_last", T1, "numeric", 0.0, "log1p(km from previous txn location)"),
    Feature("log_speed_kmh", T1, "numeric", 0.0, "log1p(implied km/h since previous txn)"),
    Feature("log_km_from_centroid", T1, "numeric", 0.0, "log1p(km from card's mean location)"),
    Feature("is_new_device", T1, "binary", 0.0, "online and device not in card's recent set"),
    Feature("card_log_devices", T1, "numeric", 0.0, "log1p(distinct recent devices)"),
    Feature("is_new_merchant", T1, "binary", 1.0, "merchant not in card's recent set"),
    Feature("is_new_country", T1, "binary", 1.0, "merchant country not in card's recent set"),
    # ---- T2: cross-entity, as of the snapshot B(t) (ADR-0016)
    Feature("device_cards_24h", T2, "numeric", 0.0, "distinct cards on this device, 24 h"),
    Feature("ip_cards_24h", T2, "numeric", 0.0, "distinct cards on this IP, 24 h"),
    Feature("merchant_log_count_1h", T2, "numeric", 0.0, "log1p(merchant txns, 1 h)"),
    Feature("merchant_cb_rate_30d", T2, "numeric", 0.002, "smoothed chargebacks / txns, 30 d"),
    Feature("card_log_count_7d", T2, "numeric", 0.0, "log1p(card txns, 7 d)"),
    Feature("card_log_amount_7d", T2, "numeric", 0.0, "log1p(card spend $, 7 d)"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURE_INDEX: dict[str, int] = {n: i for i, n in enumerate(FEATURE_NAMES)}
N_FEATURES = len(FEATURES)
DEFAULTS: tuple[float, ...] = tuple(f.default for f in FEATURES)


def names_for(*tiers: Tier) -> tuple[str, ...]:
    return tuple(f.name for f in FEATURES if f.tier in tiers)


def _spec_hash() -> str:
    payload = json.dumps(
        {"features": [asdict(f) for f in FEATURES], "params": asdict(PARAMS)},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:10]


FEATURE_SPEC_VERSION = f"3-{_spec_hash()}"
