"""Fraud scenarios.

Each scenario produces *incidents*, which are short campaigns against one card, each with a
distinct behavioural signature. The signatures are what the feature tiers in ARCHITECTURE §4
are designed to detect:

=================  ==================================================  ======================
Scenario           Signature                                           Detecting features
=================  ==================================================  ======================
card_testing       burst of tiny online charges, then a cash-out        T1 velocity counters
account_takeover   new device + distant IP + amounts far above normal   T1 device novelty, z-score
stolen_card_pos    card-present far from home while the real holder     T1 distance / implied
                   keeps shopping at home                               speed
fraud_ring         a few devices/IPs shared across many unrelated       T2 distinct cards per
                   cards                                                device / IP
mimicry            new device, but home-city IP, own categories,        Weak; anomaly model
                   plausible amounts                                    (deliberately hard)
=================  ==================================================  ======================

Merchant breaches (``compromise``) generate no transactions themselves. They feed a pool of
stolen cards that later incidents draw from, much as real breaches feed card-testing
markets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from riskpulse.simulator import catalog as cat
from riskpulse.simulator.columns import NO_ID, Txns
from riskpulse.simulator.config import FRAUD_CODES, FraudType, SimulatorConfig
from riskpulse.simulator.legit import DAY_MS
from riskpulse.simulator.population import Population, pick_from_groups, pos_key

FRAUD_ID_BASE = 1 << 40  # fraudster devices/IPs; disjoint from legitimate ids
MINUTE_MS = 60_000
HOUR_MS = 3_600_000

CARD_TEST_CATS = cat.cats("digital_goods", "general_retail")
CASHOUT_CATS = cat.cats("electronics", "gift_cards", "jewelry")
ATO_CATS = cat.cats("electronics", "gift_cards", "airlines", "jewelry")
STOLEN_POS_CATS = cat.cats("electronics", "department", "fuel", "jewelry", "clothing")
RING_CATS = cat.cats("general_retail", "electronics", "clothing", "gift_cards")


@dataclass(slots=True)
class Ring:
    city: int
    devices: list[int]
    ips: list[int]


@dataclass(slots=True)
class FraudState:
    pool_cards: list[int] = field(default_factory=list)
    pool_available_day: list[int] = field(default_factory=list)
    rings: list[Ring] = field(default_factory=list)
    next_incident: int = 0
    next_device_id: int = FRAUD_ID_BASE
    next_ip_id: int = FRAUD_ID_BASE


class _Rows:
    """Row-wise accumulator. Fraud volumes are small, so Python loops are fine here."""

    def __init__(self) -> None:
        self.cols: dict[str, list[int | float | bool]] = {
            k: []
            for k in (
                "ts_ms", "customer", "card", "merchant", "amount_cents", "ecom",
                "lat", "lon", "device", "ip", "fraud_code", "incident",
            )
        }  # fmt: skip

    def add(
        self,
        *,
        ts_ms: int,
        customer: int,
        card: int,
        merchant: int,
        amount_cents: int,
        ecom: bool,
        lat: float,
        lon: float,
        device: int,
        ip: int,
        fraud_code: int,
        incident: int,
    ) -> None:
        for k, v in (
            ("ts_ms", ts_ms), ("customer", customer), ("card", card), ("merchant", merchant),
            ("amount_cents", amount_cents), ("ecom", ecom), ("lat", lat), ("lon", lon),
            ("device", device), ("ip", ip), ("fraud_code", fraud_code), ("incident", incident),
        ):  # fmt: skip
            self.cols[k].append(v)

    def to_txns(self) -> Txns:
        n = len(self.cols["ts_ms"])
        if n == 0:
            return Txns.empty()
        c = self.cols
        return Txns(
            id_hi=np.zeros(n, np.uint64),
            id_lo=np.zeros(n, np.uint64),
            ts_ms=np.asarray(c["ts_ms"], np.int64),
            customer=np.asarray(c["customer"], np.int64),
            card=np.asarray(c["card"], np.int64),
            merchant=np.asarray(c["merchant"], np.int64),
            amount_cents=np.maximum(1, np.asarray(c["amount_cents"], np.int64)),
            ecom=np.asarray(c["ecom"], np.bool_),
            lat=np.clip(np.asarray(c["lat"], np.float64), -90, 90),
            lon=np.clip(np.asarray(c["lon"], np.float64), -180, 180),
            device=np.asarray(c["device"], np.int64),
            ip=np.asarray(c["ip"], np.int64),
            fraud_code=np.asarray(c["fraud_code"], np.int8),
            incident=np.asarray(c["incident"], np.int64),
        )


class FraudEngine:
    def __init__(self, cfg: SimulatorConfig, pop: Population, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.pop = pop
        self.state = FraudState()
        rc = cfg.fraud_ring
        n_rings = round(rc.rings_per_100k * pop.n_customers / 100_000)
        if rc.rings_per_100k > 0:
            n_rings = max(1, n_rings)
        for _ in range(n_rings):
            lo, hi = rc.devices_per_ring
            self.state.rings.append(
                Ring(
                    city=self._fraud_city(rng, p_foreign=0.4),
                    devices=[self._new_device() for _ in range(int(rng.integers(lo, hi + 1)))],
                    ips=[self._new_ip() for _ in range(int(rng.integers(1, 4)))],
                )
            )

    # ---------------------------------------------------------------- helpers
    def _new_device(self) -> int:
        self.state.next_device_id += 1
        return self.state.next_device_id - 1

    def _new_ip(self) -> int:
        self.state.next_ip_id += 1
        return self.state.next_ip_id - 1

    def _new_incident(self) -> int:
        self.state.next_incident += 1
        return self.state.next_incident - 1

    @staticmethod
    def _fraud_city(rng: np.random.Generator, p_foreign: float, avoid: int = -1) -> int:
        pool = cat.FOREIGN_CITIES if rng.random() < p_foreign else cat.DOMESTIC_CITIES
        city = int(rng.choice(pool))
        if city == avoid:
            city = int(pool[(np.searchsorted(pool, city) + 1) % pool.shape[0]])
        return city

    def _n_incidents(
        self, fraud_type: FraudType, rate_per_10k: float, day: int, rng: np.random.Generator
    ) -> int:
        lam = rate_per_10k * self.pop.n_customers / 10_000
        lam *= self.cfg.fraud_multiplier(fraud_type, day)
        return int(rng.poisson(lam))

    def _victim_card(self, day: int, rng: np.random.Generator) -> int:
        """Prefer a card stolen in an earlier breach; otherwise any card."""
        s = self.state
        if s.pool_cards and rng.random() < self.cfg.compromise.pool_usage_prob:
            ready = [i for i, d in enumerate(s.pool_available_day) if d <= day]
            if ready:
                i = ready[int(rng.integers(len(ready)))]
                s.pool_available_day.pop(i)
                return s.pool_cards.pop(i)
        return int(rng.integers(self.pop.n_total_cards))

    def _ecom_merchant(self, categories: NDArray[np.int64], rng: np.random.Generator) -> int:
        return int(pick_from_groups(self.pop.ecom_index, rng.choice(categories, size=1), rng)[0])

    def _pos_merchant(
        self, city: int, categories: NDArray[np.int64], rng: np.random.Generator
    ) -> int:
        key = pos_key(np.array([city]), rng.choice(categories, size=1))
        return int(pick_from_groups(self.pop.pos_index, key, rng)[0])

    def _cents(self, rng: np.random.Generator, median_usd: float, sigma: float) -> int:
        return round(float(rng.lognormal(np.log(median_usd), sigma)) * 100)

    # ---------------------------------------------------------------- compromise
    def compromise(self, legit: Txns, day: int, rng: np.random.Generator) -> None:
        cc = self.cfg.compromise
        n = int(rng.poisson(cc.rate_per_10k * self.pop.n_customers / 10_000))
        pos_idx = np.flatnonzero(~legit.ecom)
        if n == 0 or pos_idx.shape[0] == 0:
            return
        for _ in range(n):
            merchant = legit.merchant[pos_idx[int(rng.integers(pos_idx.shape[0]))]]
            cards = np.unique(legit.card[(legit.merchant == merchant) & ~legit.ecom])
            captured = cards[rng.random(cards.shape[0]) < cc.capture_prob]
            lo, hi = cc.lag_days
            avail = day + rng.integers(lo, hi + 1, size=captured.shape[0])
            self.state.pool_cards.extend(captured.tolist())
            self.state.pool_available_day.extend(avail.tolist())

    # ---------------------------------------------------------------- scenarios
    def card_testing(self, day: int, day_start: int, rng: np.random.Generator) -> Txns:
        sc = self.cfg.scenarios.card_testing
        rows = _Rows()
        if not sc.active(day):
            return rows.to_txns()
        code = FRAUD_CODES[FraudType.CARD_TESTING]
        for _ in range(self._n_incidents(FraudType.CARD_TESTING, sc.rate_per_10k, day, rng)):
            card = self._victim_card(day, rng)
            cust = int(self.pop.card_customer[card])
            city = self._fraud_city(rng, p_foreign=0.4)
            dev, ip, inc = self._new_device(), self._new_ip(), self._new_incident()
            lat = cat.CITY_LAT[city] + rng.normal(0, 0.05)
            lon = cat.CITY_LON[city] + rng.normal(0, 0.05)
            test_merchants = [self._ecom_merchant(CARD_TEST_CATS, rng) for _ in range(2)]
            k = int(rng.integers(3, 13))
            ts = day_start + int(rng.integers(DAY_MS)) + np.cumsum(rng.exponential(25_000, k))
            for t in ts.astype(np.int64).tolist():
                rows.add(
                    ts_ms=t, customer=cust, card=card,
                    merchant=test_merchants[int(rng.random() < 0.3)],
                    amount_cents=int(rng.integers(50, 500)), ecom=True, lat=lat, lon=lon,
                    device=dev, ip=ip, fraud_code=code, incident=inc,
                )  # fmt: skip
            if rng.random() < 0.8:  # cash-out after a successful test
                m = int(rng.integers(1, 4))
                t0 = int(ts[-1]) + int(rng.exponential(15 * MINUTE_MS))
                cash_ts = t0 + np.cumsum(rng.exponential(3 * MINUTE_MS, m)).astype(np.int64)
                for t in cash_ts.tolist():
                    rows.add(
                        ts_ms=t, customer=cust, card=card,
                        merchant=self._ecom_merchant(CASHOUT_CATS, rng),
                        amount_cents=self._cents(rng, 350, 0.6), ecom=True, lat=lat, lon=lon,
                        device=dev, ip=ip, fraud_code=code, incident=inc,
                    )  # fmt: skip
        return rows.to_txns()

    def account_takeover(self, day: int, day_start: int, rng: np.random.Generator) -> Txns:
        sc = self.cfg.scenarios.account_takeover
        rows = _Rows()
        if not sc.active(day):
            return rows.to_txns()
        code = FRAUD_CODES[FraudType.ACCOUNT_TAKEOVER]
        p = self.pop.ecom_propensity / self.pop.ecom_propensity.sum()
        for _ in range(self._n_incidents(FraudType.ACCOUNT_TAKEOVER, sc.rate_per_10k, day, rng)):
            cust = int(rng.choice(self.pop.n_customers, p=p))
            card = int(self.pop.card_offset[cust] + rng.integers(self.pop.n_cards[cust]))
            city = self._fraud_city(rng, 0.3, avoid=int(self.pop.home_city[cust]))
            dev, ip, inc = self._new_device(), self._new_ip(), self._new_incident()
            lat = cat.CITY_LAT[city] + rng.normal(0, 0.05)
            lon = cat.CITY_LON[city] + rng.normal(0, 0.05)
            typical = 60.0 * float(self.pop.spend_scale[cust])
            k = int(rng.integers(2, 7))
            ts = (
                day_start
                + int(rng.integers(DAY_MS))
                + np.cumsum(rng.exponential(40 * MINUTE_MS, k))
            )
            for t in ts.astype(np.int64).tolist():
                rows.add(
                    ts_ms=t, customer=cust, card=card,
                    merchant=self._ecom_merchant(ATO_CATS, rng),
                    amount_cents=round(typical * float(rng.uniform(3, 10)) * 100),
                    ecom=True, lat=lat, lon=lon, device=dev, ip=ip, fraud_code=code, incident=inc,
                )  # fmt: skip
        return rows.to_txns()

    def stolen_card_pos(self, day: int, day_start: int, rng: np.random.Generator) -> Txns:
        sc = self.cfg.scenarios.stolen_card_pos
        rows = _Rows()
        if not sc.active(day):
            return rows.to_txns()
        code = FRAUD_CODES[FraudType.STOLEN_CARD_POS]
        for _ in range(self._n_incidents(FraudType.STOLEN_CARD_POS, sc.rate_per_10k, day, rng)):
            card = self._victim_card(day, rng)
            cust = int(self.pop.card_customer[card])
            city = self._fraud_city(rng, 0.25, avoid=int(self.pop.home_city[cust]))
            inc = self._new_incident()
            k = int(rng.integers(2, 9))
            ts = (
                day_start
                + int(rng.integers(DAY_MS))
                + np.cumsum(rng.exponential(45 * MINUTE_MS, k))
            )
            for t in ts.astype(np.int64).tolist():
                m = self._pos_merchant(city, STOLEN_POS_CATS, rng)
                rows.add(
                    ts_ms=t, customer=cust, card=card, merchant=m,
                    amount_cents=self._cents(rng, 160, 0.8), ecom=False,
                    lat=float(self.pop.m_lat[m]), lon=float(self.pop.m_lon[m]),
                    device=NO_ID, ip=NO_ID, fraud_code=code, incident=inc,
                )  # fmt: skip
        return rows.to_txns()

    def fraud_ring(self, day: int, day_start: int, rng: np.random.Generator) -> Txns:
        rc = self.cfg.fraud_ring
        rows = _Rows()
        if day < rc.active_from_day:
            return rows.to_txns()
        code = FRAUD_CODES[FraudType.FRAUD_RING]
        for ring in self.state.rings:
            if rng.random() < rc.device_rotation_prob:  # rings slowly burn devices
                ring.devices[int(rng.integers(len(ring.devices)))] = self._new_device()
        n = (
            self._n_incidents(FraudType.FRAUD_RING, rc.rate_per_10k, day, rng)
            if self.state.rings
            else 0
        )
        for _ in range(n):
            ring = self.state.rings[int(rng.integers(len(self.state.rings)))]
            card = self._victim_card(day, rng)
            cust = int(self.pop.card_customer[card])
            inc = self._new_incident()
            dev = ring.devices[int(rng.integers(len(ring.devices)))]
            ip = ring.ips[int(rng.integers(len(ring.ips)))]
            t = day_start + int(rng.integers(DAY_MS))
            for _j in range(int(rng.integers(1, 4))):
                rows.add(
                    ts_ms=t, customer=cust, card=card,
                    merchant=self._ecom_merchant(RING_CATS, rng),
                    amount_cents=self._cents(rng, 120, 0.5), ecom=True,
                    lat=cat.CITY_LAT[ring.city] + rng.normal(0, 0.05),
                    lon=cat.CITY_LON[ring.city] + rng.normal(0, 0.05),
                    device=dev, ip=ip, fraud_code=code, incident=inc,
                )  # fmt: skip
                t += int(rng.exponential(10 * MINUTE_MS))
        return rows.to_txns()

    def mimicry(self, day: int, day_start: int, rng: np.random.Generator) -> Txns:
        sc = self.cfg.scenarios.mimicry
        rows = _Rows()
        if not sc.active(day):
            return rows.to_txns()
        code = FRAUD_CODES[FraudType.MIMICRY]
        pop = self.pop
        for _ in range(self._n_incidents(FraudType.MIMICRY, sc.rate_per_10k, day, rng)):
            cust = int(rng.integers(pop.n_customers))
            card = int(pop.card_offset[cust] + rng.integers(pop.n_cards[cust]))
            dev, ip, inc = self._new_device(), self._new_ip(), self._new_incident()
            # Draw from the victim's own category mix, restricted to online-capable categories.
            mix = np.diff(np.concatenate(([0.0], pop.cat_cum[cust])))
            mix = mix * (cat.CAT_ECOM_SHARE > 0)
            for _j in range(int(rng.integers(1, 5))):
                c = int(rng.choice(len(cat.CATEGORIES), p=mix / mix.sum()))
                hour = float(rng.normal(pop.peak_hour[cust], pop.hour_spread[cust])) % 24.0
                amt = np.exp(cat.CAT_LOG_MEDIAN[c] + cat.CAT_SIGMA[c] * rng.standard_normal())
                amt *= float(pop.spend_scale[cust]) * float(rng.uniform(1.0, 2.5))
                rows.add(
                    ts_ms=day_start + int(hour * HOUR_MS), customer=cust, card=card,
                    merchant=self._ecom_merchant(np.array([c]), rng),
                    amount_cents=round(amt * 100), ecom=True,
                    lat=float(pop.home_lat[cust]) + rng.normal(0, 0.02),
                    lon=float(pop.home_lon[cust]) + rng.normal(0, 0.02),
                    device=dev, ip=ip, fraud_code=code, incident=inc,
                )  # fmt: skip
        return rows.to_txns()

    def report_prob(self, fraud_code: int) -> float:
        by_code = {
            FRAUD_CODES[FraudType.CARD_TESTING]: self.cfg.scenarios.card_testing.report_prob,
            FRAUD_CODES[
                FraudType.ACCOUNT_TAKEOVER
            ]: self.cfg.scenarios.account_takeover.report_prob,
            FRAUD_CODES[FraudType.STOLEN_CARD_POS]: self.cfg.scenarios.stolen_card_pos.report_prob,
            FRAUD_CODES[FraudType.FRAUD_RING]: self.cfg.fraud_ring.report_prob,
            FRAUD_CODES[FraudType.MIMICRY]: self.cfg.scenarios.mimicry.report_prob,
        }
        return by_code[fraud_code]
