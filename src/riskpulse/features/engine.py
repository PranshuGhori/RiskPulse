"""Reference feature engine: the executable specification of every feature.

It processes the event stream (transactions and labels) one event at a time, in canonical
order, exactly as the online scorer will. Features for a transaction are computed from
state *before* that transaction is applied, so point-in-time correctness holds by
construction rather than by careful joins.

The same class serves three roles:

1. **Offline backfill** (:mod:`riskpulse.features.backfill`), which replays history to build
   training data.
2. **Specification** for the online path (Phase 3: Redis/Lua T1 state, stream-aggregated
   T2 snapshots) and the C++ engine (Phase 5). Both are parity-tested against this one.
   The online path shares this module's feature *transforms*: :func:`t1_features` turns a
   card's pre-transaction quantities (:class:`T1Snapshot`) into features, and
   :func:`t2_features` does the same for T2 (:class:`T2Values`). Only state storage and
   state transitions are implemented twice (here and in ``online/t1.lua``).
3. **Replay-safety reference** (ADR-0006). A duplicate ``txn_id`` returns the *stored*
   features of its first delivery and does not touch state.

State is bounded per entity (capped LRU lists, pruned buckets), so the online equivalent
fits Redis memory limits. The bounds are part of the spec version.
"""

from __future__ import annotations

import contextlib
import math
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

from riskpulse.features.spec import N_FEATURES, PARAMS, FeatureParams, t2_ref

_TWO_PI = 2.0 * math.pi
_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
_EARTH_KM = 6371.0088


@dataclass(frozen=True, slots=True)
class TxnIn:
    txn_id: str
    ts: int  # event time, epoch ms
    card: str
    merchant: str
    mcc: int
    amount_cents: int
    ecom: bool
    lat: float
    lon: float
    issuer_country: str
    merchant_country: str
    device: str | None
    ip: str | None


@dataclass(frozen=True, slots=True)
class LabelIn:
    txn_id: str
    ts: int  # label time, epoch ms
    card: str
    merchant: str | None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * _EARTH_KM * math.asin(math.sqrt(min(1.0, max(0.0, a))))


class T1Snapshot(NamedTuple):
    """A card's state just before a transaction: every T1 feature is a function of this.

    The online Lua script returns exactly these quantities (window queries and set
    membership already evaluated), so offline and online share :func:`t1_features`.
    """

    n: int
    first_ts: int
    last_ts: int
    last_lat: float
    last_lon: float
    sum_lat: float
    sum_lon: float
    mean: float  # Welford over log-amount
    m2: float
    sum_sin: float
    sum_cos: float
    c10: int
    small10: int
    c1h: int
    a1h: int
    c24: int
    a24: int
    distinct_1h: int
    n_devices: int
    device_known: bool
    merchant_known: bool
    country_known: bool


class T2Values(NamedTuple):
    """Raw T2 quantities as of the snapshot anchor; ``m_*`` are None for an unseen merchant."""

    device_cards: int
    ip_cards: int
    m_count_1h: int | None
    m_txn_30d: int | None
    m_cb_30d: int | None
    c7: int
    a7: int


def hour_angle(ts: int) -> float:
    return _TWO_PI * (ts % _DAY_MS) / _DAY_MS


def t0_features(t: TxnIn) -> tuple[float, ...]:
    angle = hour_angle(t.ts)
    dow = (t.ts // _DAY_MS + 3) % 7  # 1970-01-01 was a Thursday; Monday = 0
    dow_angle = _TWO_PI * dow / 7.0
    return (
        math.log1p(t.amount_cents / 100.0),
        math.sin(angle),
        math.cos(angle),
        math.sin(dow_angle),
        math.cos(dow_angle),
        1.0 if t.ecom else 0.0,
        1.0 if t.issuer_country != t.merchant_country else 0.0,
        float(t.mcc),
    )


def t1_features(t: TxnIn, s: T1Snapshot, p: FeatureParams = PARAMS) -> tuple[float, ...]:
    n = s.n
    if n:
        gap_s = max(0.0, (t.ts - s.last_ts) / 1000.0)
        km_last = haversine_km(s.last_lat, s.last_lon, t.lat, t.lon)
        speed = km_last / max(gap_s / 3600.0, p.speed_min_hours)
        km_centroid = haversine_km(s.sum_lat / n, s.sum_lon / n, t.lat, t.lon)
    else:
        gap_s = p.first_txn_gap_s
        km_last = speed = km_centroid = 0.0

    z = hour_dev = 0.0
    if n >= p.min_history_for_stats:
        std = math.sqrt(s.m2 / (n - 1)) if n > 1 else 0.0
        z = (math.log1p(t.amount_cents / 100.0) - s.mean) / max(std, 0.05)
        z = max(-10.0, min(10.0, z))
        mean_angle = math.atan2(s.sum_sin, s.sum_cos)
        diff = abs((hour_angle(t.ts) - mean_angle + math.pi) % _TWO_PI - math.pi)
        hour_dev = diff * 24.0 / _TWO_PI

    new_device = 1.0 if t.ecom and (t.device is None or not s.device_known) else 0.0
    return (
        0.0 if n else 1.0,
        math.log1p(gap_s),
        float(s.c10),
        float(s.c1h),
        float(s.c24),
        math.log1p(s.a1h / 100.0),
        math.log1p(s.a24 / 100.0),
        float(s.small10),
        float(s.distinct_1h),
        z,
        hour_dev,
        math.log1p(km_last),
        math.log1p(speed),
        math.log1p(km_centroid),
        new_device,
        math.log1p(s.n_devices),
        0.0 if s.merchant_known else 1.0,
        0.0 if s.country_known else 1.0,
    )


def t2_features(v: T2Values, p: FeatureParams = PARAMS) -> tuple[float, ...]:
    if v.m_count_1h is None or v.m_txn_30d is None or v.m_cb_30d is None:
        m_count = 0
        cb_rate = p.chargeback_prior_rate
    else:
        m_count = v.m_count_1h
        strength = p.chargeback_prior_strength
        cb_rate = (v.m_cb_30d + strength * p.chargeback_prior_rate) / (v.m_txn_30d + strength)
    return (
        float(v.device_cards),
        float(v.ip_cards),
        math.log1p(m_count),
        cb_rate,
        math.log1p(v.c7),
        math.log1p(v.a7 / 100.0),
    )


class BucketWindow:
    """Time-bucketed (count, amount, small-count) window. See spec.py for the definition."""

    __slots__ = ("buckets", "k", "newest", "width")

    def __init__(self, width_ms: int, k: int) -> None:
        self.width = width_ms
        self.k = k
        self.buckets: dict[int, list[int]] = {}
        self.newest = -(1 << 62)

    def add(self, ts: int, amount_cents: int, small: int) -> None:
        b = ts // self.width
        entry = self.buckets.get(b)
        if entry is None:
            self.buckets[b] = [1, amount_cents, small]
        else:
            entry[0] += 1
            entry[1] += amount_cents
            entry[2] += small
        if b > self.newest:
            self.newest = b
            if len(self.buckets) > self.k:
                lo = b - self.k
                for old in [x for x in self.buckets if x <= lo]:
                    del self.buckets[old]

    def query(self, ref_ts: int) -> tuple[int, int, int]:
        cur = ref_ts // self.width
        lo = cur - self.k
        n = amt = small = 0
        for b, (c, a, s) in self.buckets.items():
            if lo < b <= cur:
                n += c
                amt += a
                small += s
        return n, amt, small


def _lru_touch(items: list[str], value: str, cap: int) -> None:
    """Move ``value`` to the front of ``items``, keeping at most ``cap`` entries."""
    with contextlib.suppress(ValueError):
        items.remove(value)
    items.insert(0, value)
    del items[cap:]


class _Card:
    __slots__ = (
        "countries",
        "devices",
        "first_ts",
        "last_lat",
        "last_lon",
        "last_ts",
        "m2",
        "mean",
        "merchants",
        "n",
        "recent",
        "sum_cos",
        "sum_lat",
        "sum_lon",
        "sum_sin",
        "w1h",
        "w10m",
        "w24h",
    )  # fmt: skip

    def __init__(self, p: FeatureParams) -> None:
        self.n = 0
        self.first_ts = 0
        self.last_ts = 0
        self.last_lat = 0.0
        self.last_lon = 0.0
        self.mean = 0.0  # Welford over log-amount
        self.m2 = 0.0
        self.sum_lat = 0.0
        self.sum_lon = 0.0
        self.sum_sin = 0.0
        self.sum_cos = 0.0
        self.w10m = BucketWindow(*p.w_card_10m)
        self.w1h = BucketWindow(*p.w_card_1h)
        self.w24h = BucketWindow(*p.w_card_24h)
        self.recent: deque[tuple[int, str]] = deque(maxlen=p.distinct_merchants_cap)
        self.merchants: list[str] = []
        self.devices: list[str] = []
        self.countries: list[str] = []


class _Merchant:
    __slots__ = ("cb30", "txn30", "w1h")

    def __init__(self, p: FeatureParams) -> None:
        self.w1h = BucketWindow(*p.w_merchant_1h)
        self.txn30 = BucketWindow(*p.w_merchant_30d)
        self.cb30 = BucketWindow(*p.w_merchant_30d)


class T2State:
    """Cross-entity T2 state. Shared by the reference engine and the stream aggregator.

    The value of every query depends only on the *set* of events applied with timestamp
    ``<= ref`` (sums, and per-card ``max`` timestamps), not on their order. That is what lets
    a stream processor that applies events in arrival order reproduce the reference exactly.
    """

    def __init__(self, p: FeatureParams = PARAMS) -> None:
        self.p = p
        self.card7: dict[str, BucketWindow] = {}
        self.devices: dict[str, dict[str, int]] = {}  # device -> card -> last ts
        self.ips: dict[str, dict[str, int]] = {}
        self.merchants: dict[str, _Merchant] = {}

    def apply_txn(self, t: TxnIn) -> None:
        p = self.p
        if t.device is not None:
            d = self.devices.setdefault(t.device, {})
            d[t.card] = max(d.get(t.card, t.ts), t.ts)
        if t.ip is not None:
            d = self.ips.setdefault(t.ip, {})
            d[t.card] = max(d.get(t.card, t.ts), t.ts)
        m = self.merchants.get(t.merchant)
        if m is None:
            m = self.merchants[t.merchant] = _Merchant(p)
        m.w1h.add(t.ts, t.amount_cents, 0)
        m.txn30.add(t.ts, t.amount_cents, 0)
        w = self.card7.get(t.card)
        if w is None:
            w = self.card7[t.card] = BucketWindow(*p.w_card_7d)
        w.add(t.ts, t.amount_cents, 0)

    def apply_label(self, lab: LabelIn) -> None:
        if lab.merchant is None:
            return
        m = self.merchants.get(lab.merchant)
        if m is None:
            m = self.merchants[lab.merchant] = _Merchant(self.p)
        m.cb30.add(lab.ts, 0, 0)

    def distinct_cards(self, table: dict[str, dict[str, int]], key: str | None, ref: int) -> int:
        if key is None:
            return 0
        cards = table.get(key)
        if not cards:
            return 0
        horizon = ref - self.p.entity_distinct_window_ms
        stale = [c for c, ts in cards.items() if ts <= horizon]
        for c in stale:
            del cards[c]
        return len(cards)

    def merchant_counts(self, merchant: str, ref: int) -> tuple[int, int, int] | None:
        m = self.merchants.get(merchant)
        if m is None:
            return None
        return m.w1h.query(ref)[0], m.txn30.query(ref)[0], m.cb30.query(ref)[0]

    def card_7d(self, card: str, ref: int) -> tuple[int, int]:
        w = self.card7.get(card)
        if w is None:
            return 0, 0
        c7, a7, _ = w.query(ref)
        return c7, a7

    def values(self, t: TxnIn, ref: int) -> T2Values:
        mc = self.merchant_counts(t.merchant, ref)
        c7, a7 = self.card_7d(t.card, ref)
        return T2Values(
            self.distinct_cards(self.devices, t.device, ref),
            self.distinct_cards(self.ips, t.ip, ref),
            mc[0] if mc else None,
            mc[1] if mc else None,
            mc[2] if mc else None,
            c7,
            a7,
        )


class FeatureEngine:
    def __init__(
        self, params: FeatureParams = PARAMS, dedupe_ttl_ms: int | None = 86_400_000
    ) -> None:
        self.p = params
        self.dedupe_ttl_ms = dedupe_ttl_ms
        self._cards: dict[str, _Card] = {}
        self.t2 = T2State(params)
        self._pending_txns: deque[TxnIn] = deque()
        self._pending_labels: deque[LabelIn] = deque()
        self._seen: dict[str, tuple[float, ...]] = {}
        self._seen_order: deque[tuple[int, str]] = deque()
        self.duplicates = 0

    # ------------------------------------------------------------------ public API
    def on_label(self, label: LabelIn) -> None:
        """Labels arrive in label-time order; they become visible in a later T2 snapshot."""
        self._pending_labels.append(label)

    def on_transaction(self, t: TxnIn) -> tuple[float, ...]:
        ref = t2_ref(t.ts, self.p)
        self._advance_t2(ref)

        if self.dedupe_ttl_ms is not None:
            self._expire_seen(t.ts)
            prior = self._seen.get(t.txn_id)
            if prior is not None:
                self.duplicates += 1
                return prior

        card = self._cards.get(t.card)
        if card is None:
            card = self._cards[t.card] = _Card(self.p)
        snap = self.t1_snapshot(t, card)
        feats = (
            *t0_features(t),
            *t1_features(t, snap, self.p),
            *t2_features(self.t2.values(t, ref), self.p),
        )
        self._apply_t1(t, card)
        self._pending_txns.append(t)

        if self.dedupe_ttl_ms is not None:
            self._seen[t.txn_id] = feats
            self._seen_order.append((t.ts, t.txn_id))
        return feats

    def on_transaction_t2(self, t: TxnIn) -> T2Values:
        """The T2 half of :meth:`on_transaction` alone: advance, query, then queue ``t``.

        For entity-partitioned replays (ADR-0023). Fed only one merchant's (or device's, or
        IP's) events, the engine returns that entity's T2 quantities exactly as a full
        replay would, because every T2 query depends only on the queried entity's events
        with timestamp ``<= ref`` (see :class:`T2State`). T1 state is not touched.
        """
        ref = t2_ref(t.ts, self.p)
        self._advance_t2(ref)
        values = self.t2.values(t, ref)
        self._pending_txns.append(t)
        return values

    @property
    def n_cards(self) -> int:
        return len(self._cards)

    # ------------------------------------------------------------------ T1
    def t1_snapshot(self, t: TxnIn, c: _Card) -> T1Snapshot:
        c10, _, small10 = c.w10m.query(t.ts)
        c1h, a1h, _ = c.w1h.query(t.ts)
        c24, a24, _ = c.w24h.query(t.ts)
        horizon = t.ts - self.p.distinct_merchants_window_ms
        return T1Snapshot(
            c.n, c.first_ts, c.last_ts, c.last_lat, c.last_lon, c.sum_lat, c.sum_lon,
            c.mean, c.m2, c.sum_sin, c.sum_cos, c10, small10, c1h, a1h, c24, a24,
            len({m for ts, m in c.recent if ts > horizon}),
            len(c.devices),
            t.device is not None and t.device in c.devices,
            t.merchant in c.merchants,
            t.merchant_country in c.countries,
        )  # fmt: skip

    def _apply_t1(self, t: TxnIn, c: _Card) -> None:
        p = self.p
        if c.n == 0:
            c.first_ts = t.ts
        c.n += 1
        la = math.log1p(t.amount_cents / 100.0)
        delta = la - c.mean
        c.mean += delta / c.n
        c.m2 += delta * (la - c.mean)
        c.last_ts = max(c.last_ts, t.ts)
        c.last_lat, c.last_lon = t.lat, t.lon
        c.sum_lat += t.lat
        c.sum_lon += t.lon
        angle = hour_angle(t.ts)
        c.sum_sin += math.sin(angle)
        c.sum_cos += math.cos(angle)
        small = 1 if t.amount_cents < p.small_amount_cents else 0
        c.w10m.add(t.ts, t.amount_cents, small)
        c.w1h.add(t.ts, t.amount_cents, small)
        c.w24h.add(t.ts, t.amount_cents, small)
        # Keep only the exact 1 h window (bounded by the cap): entries older than the
        # horizon can never count again because a card's event times are non-decreasing.
        horizon = t.ts - p.distinct_merchants_window_ms
        recent = c.recent
        while recent and recent[0][0] <= horizon:
            recent.popleft()
        recent.append((t.ts, t.merchant))
        _lru_touch(c.merchants, t.merchant, p.recent_merchants_cap)
        _lru_touch(c.countries, t.merchant_country, p.recent_countries_cap)
        if t.ecom and t.device is not None:
            _lru_touch(c.devices, t.device, p.recent_devices_cap)

    # ------------------------------------------------------------------ T2
    def _advance_t2(self, ref: int) -> None:
        """Apply every queued transaction and label with timestamp <= ref."""
        q = self._pending_txns
        while q and q[0].ts <= ref:
            self.t2.apply_txn(q.popleft())
        lq = self._pending_labels
        while lq and lq[0].ts <= ref:
            self.t2.apply_label(lq.popleft())

    # ------------------------------------------------------------------ dedupe
    def _expire_seen(self, now: int) -> None:
        if self.dedupe_ttl_ms is None:
            return
        horizon = now - self.dedupe_ttl_ms
        order = self._seen_order
        while order and order[0][0] < horizon:
            _, tid = order.popleft()
            self._seen.pop(tid, None)


if N_FEATURES != 8 + 18 + 6:  # pragma: no cover - guards spec/engine drift at import
    raise ImportError("engine output layout must match spec.FEATURES")
