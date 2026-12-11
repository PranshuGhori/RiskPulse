"""Legitimate customer behaviour, generated one day at a time with vectorised NumPy.

Per customer and day:

* **Volume:** a Poisson count from the customer's daily rate, times a day-of-week factor (and
  slightly lower while travelling).
* **When:** a mixture model. 85% of transactions fall near the customer's peak hour, the rest
  anywhere in the day, which gives a realistic night-time tail.
* **What:** a category from the customer's personal category mix, then a merchant weighted by
  popularity. Card-present purchases go to a merchant in the city where the customer is.
* **How much:** a category log-normal, times the customer's spending scale and any drift
  multiplier.
* **Where:** card-present transactions take the merchant's location. Online transactions take
  the IP geolocation, which is the customer's current city.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from riskpulse.simulator import catalog as cat
from riskpulse.simulator.columns import NO_ID, Txns
from riskpulse.simulator.config import PopulationConfig
from riskpulse.simulator.population import Population, pick_from_groups, pos_key

DAY_MS = 86_400_000
# Monday..Sunday
DOW_MULTIPLIER = np.array([0.95, 0.95, 1.0, 1.0, 1.1, 1.15, 0.85])


@dataclass(slots=True)
class TravelState:
    until_day: NDArray[np.int64]  # travelling while day < until_day
    city: NDArray[np.int64]
    ip: NDArray[np.int64]

    @classmethod
    def initial(cls, n: int) -> TravelState:
        return cls(
            until_day=np.full(n, -1, dtype=np.int64),
            city=np.full(n, -1, dtype=np.int64),
            ip=np.full(n, NO_ID, dtype=np.int64),
        )


def advance_travel(
    pop: Population,
    travel: TravelState,
    cfg: PopulationConfig,
    day: int,
    rng: np.random.Generator,
) -> NDArray[np.bool_]:
    """Start new trips for today and return the mask of customers who are away from home."""
    n = pop.n_customers
    away = travel.until_day > day
    start = ~away & (rng.random(n) < cfg.travel_start_prob)
    k = int(start.sum())
    if k:
        intl = rng.random(k) < cfg.international_travel_prob
        dest = np.where(
            intl,
            rng.choice(cat.FOREIGN_CITIES, size=k),
            rng.choice(cat.DOMESTIC_CITIES, size=k),
        )
        home = pop.home_city[start]
        clash = dest == home
        dest[clash] = cat.DOMESTIC_CITIES[(dest[clash] + 1) % cat.DOMESTIC_CITIES.shape[0]]
        lo, hi = cfg.travel_days
        travel.until_day[start] = day + rng.integers(lo, hi + 1, size=k)
        travel.city[start] = dest
        travel.ip[start] = np.arange(pop.next_ip_id, pop.next_ip_id + k)
        pop.next_ip_id += k
    return travel.until_day > day


def advance_devices(pop: Population, cfg: PopulationConfig, rng: np.random.Generator) -> None:
    """Some customers replace a device today (phone upgrade, new laptop)."""
    churn = np.flatnonzero(rng.random(pop.n_customers) < cfg.device_churn_prob)
    if churn.shape[0]:
        slot = pop.device_offset[churn] + (
            rng.random(churn.shape[0]) * pop.n_devices[churn]
        ).astype(np.int64)
        pop.device_ids[slot] = np.arange(pop.next_device_id, pop.next_device_id + churn.shape[0])
        pop.next_device_id += int(churn.shape[0])


def generate_legit(
    pop: Population,
    travel: TravelState,
    away: NDArray[np.bool_],
    *,
    day_start_ms: int,
    dow: int,
    spend_multiplier: float,
    ecom_multiplier: float,
    one_off_device_prob: float,
    rng: np.random.Generator,
) -> Txns:
    rate = pop.daily_rate * DOW_MULTIPLIER[dow] * np.where(away, 0.8, 1.0)
    counts = rng.poisson(rate)
    cust = np.repeat(np.arange(pop.n_customers, dtype=np.int64), counts)
    n = cust.shape[0]

    # card
    card = pop.card_offset[cust] + (rng.random(n) * pop.n_cards[cust]).astype(np.int64)

    # category from the customer's personal mix (vectorised inverse CDF)
    u = rng.random(n)
    category = (pop.cat_cum[cust] < u[:, None]).sum(axis=1).astype(np.int64)
    category = np.minimum(category, len(cat.CATEGORIES) - 1)

    # channel
    share = cat.CAT_ECOM_SHARE[category]
    p_ecom = np.clip(share * (0.4 + 1.2 * pop.ecom_propensity[cust]) * ecom_multiplier, 0, 1)
    p_ecom = np.where(share >= 1.0, 1.0, np.where(share <= 0.0, 0.0, p_ecom))
    ecom = rng.random(n) < p_ecom

    # where the customer is today
    cust_away = away[cust]
    city_now = np.where(cust_away, travel.city[cust], pop.home_city[cust])

    # merchant
    merchant = np.empty(n, dtype=np.int64)
    merchant[ecom] = pick_from_groups(pop.ecom_index, category[ecom], rng)
    pos = ~ecom
    merchant[pos] = pick_from_groups(pop.pos_index, pos_key(city_now[pos], category[pos]), rng)

    # time of day
    peaked = rng.random(n) < 0.85
    hour = (
        np.where(
            peaked,
            rng.normal(pop.peak_hour[cust], pop.hour_spread[cust]),
            rng.uniform(0.0, 24.0, n),
        )
        % 24.0
    )
    ts_ms = day_start_ms + (hour * 3_600_000).astype(np.int64)

    # amount
    log_amt = cat.CAT_LOG_MEDIAN[category] + cat.CAT_SIGMA[category] * rng.standard_normal(n)
    dollars = np.exp(log_amt) * pop.spend_scale[cust] * spend_multiplier
    amount_cents = np.maximum(50, np.round(dollars * 100)).astype(np.int64)

    # location: merchant for card-present, IP geolocation for online
    geo_lat = np.where(
        cust_away, cat.CITY_LAT[city_now] + rng.normal(0, 0.05, n), pop.home_lat[cust]
    )
    geo_lon = np.where(
        cust_away, cat.CITY_LON[city_now] + rng.normal(0, 0.05, n), pop.home_lon[cust]
    )
    lat = np.where(ecom, geo_lat, pop.m_lat[merchant])
    lon = np.where(ecom, geo_lon, pop.m_lon[merchant])

    # device / IP only exist for online transactions
    slot = pop.device_offset[cust] + (rng.random(n) * pop.n_devices[cust]).astype(np.int64)
    dev_pick = pop.device_ids[slot]
    one_off = ecom & (rng.random(n) < one_off_device_prob)  # borrowed or work device
    k = int(one_off.sum())
    dev_pick[one_off] = np.arange(pop.next_device_id, pop.next_device_id + k)
    pop.next_device_id += k
    ip_now = np.where(cust_away, travel.ip[cust], pop.home_ip[cust])
    device = np.where(ecom, dev_pick, NO_ID)
    ip = np.where(ecom, ip_now, NO_ID)

    return Txns(
        id_hi=np.zeros(n, np.uint64),
        id_lo=np.zeros(n, np.uint64),
        ts_ms=ts_ms,
        customer=cust,
        card=card,
        merchant=merchant,
        amount_cents=amount_cents,
        ecom=ecom,
        lat=lat,
        lon=lon,
        device=device,
        ip=ip,
        fraud_code=np.zeros(n, np.int8),
        incident=np.full(n, NO_ID, dtype=np.int64),
    )
