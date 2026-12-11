"""The synthetic world: customers, cards, devices, IPs and merchants.

All entities are generated once, up front, from the population RNG stream. Each customer
gets a stable behavioural profile (home location, spending scale, transaction rate,
category mix, online propensity, active hours). Legitimate traffic follows these profiles,
and the gap between that behaviour and fraudulent behaviour is what the models must learn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from riskpulse.simulator import catalog as cat
from riskpulse.simulator.config import PopulationConfig

GroupIndex = dict[int, tuple[NDArray[np.int64], NDArray[np.float64]]]


@dataclass(slots=True)
class Population:
    n_customers: int
    # customer profile
    home_city: NDArray[np.int64]
    home_lat: NDArray[np.float64]
    home_lon: NDArray[np.float64]
    issuer_country: NDArray[np.int16]
    spend_scale: NDArray[np.float64]
    daily_rate: NDArray[np.float64]
    cat_cum: NDArray[np.float64]  # (n_customers, n_categories) cumulative category mix
    ecom_propensity: NDArray[np.float64]
    peak_hour: NDArray[np.float64]
    hour_spread: NDArray[np.float64]
    card_offset: NDArray[np.int64]
    n_cards: NDArray[np.int64]
    device_offset: NDArray[np.int64]
    n_devices: NDArray[np.int64]
    device_ids: NDArray[np.int64]  # flat table; customer c owns [offset, offset + n_devices)
    home_ip: NDArray[np.int64]
    card_customer: NDArray[np.int64]
    # merchants
    m_city: NDArray[np.int64]
    m_cat: NDArray[np.int64]
    m_lat: NDArray[np.float64]
    m_lon: NDArray[np.float64]
    m_country: NDArray[np.int16]
    m_online: NDArray[np.bool_]
    pos_index: GroupIndex  # key: city * n_categories + category
    ecom_index: GroupIndex  # key: category
    # Next free ids for legitimate entities created during the simulation (new devices,
    # travel IPs). Fraud uses a disjoint id space (FRAUD_ID_BASE), so legitimate behaviour is
    # identical whatever the fraud configuration. Ids are made opaque on output, so the
    # split leaks nothing.
    next_device_id: int
    next_ip_id: int

    @property
    def n_total_cards(self) -> int:
        return int(self.card_customer.shape[0])


def pos_key(city: NDArray[np.int64], category: NDArray[np.int64]) -> NDArray[np.int64]:
    return city * len(cat.CATEGORIES) + category


def pick_from_groups(
    index: GroupIndex, keys: NDArray[np.int64], rng: np.random.Generator
) -> NDArray[np.int64]:
    """Draw one merchant per key, weighted by popularity within each key's group."""
    out = np.empty(keys.shape[0], dtype=np.int64)
    if keys.shape[0] == 0:
        return out
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    uniq, starts = np.unique(sorted_keys, return_index=True)
    bounds = np.append(starts, sorted_keys.shape[0])
    for k, s, e in zip(uniq.tolist(), bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
        ids, cum = index[k]
        j = np.searchsorted(cum, rng.random(e - s), side="right")
        out[order[s:e]] = ids[np.minimum(j, ids.shape[0] - 1)]
    return out


def _build_index(keys: NDArray[np.int64], weights: NDArray[np.float64]) -> GroupIndex:
    index: GroupIndex = {}
    order = np.argsort(keys, kind="stable")
    uniq, starts = np.unique(keys[order], return_index=True)
    bounds = np.append(starts, order.shape[0])
    for k, s, e in zip(uniq.tolist(), bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
        ids = order[s:e]
        cum = np.cumsum(weights[ids])
        index[k] = (ids.astype(np.int64), cum / cum[-1])
    return index


def build_population(cfg: PopulationConfig, rng: np.random.Generator) -> Population:
    n = cfg.n_customers
    n_cat = len(cat.CATEGORIES)

    # --- customers
    city_p = cat.CITY_WEIGHT / cat.CITY_WEIGHT.sum()
    home_city = rng.choice(len(cat.CITIES), size=n, p=city_p)
    home_lat = cat.CITY_LAT[home_city] + rng.normal(0, 0.10, n)
    home_lon = cat.CITY_LON[home_city] + rng.normal(0, 0.10, n)
    spend_scale = rng.lognormal(0.0, 0.35, n)
    daily_rate = rng.gamma(shape=2.0, scale=cfg.mean_daily_txns / 2.0, size=n)
    mix = rng.dirichlet(cat.CAT_POPULARITY * 20.0, size=n)
    cat_cum = np.cumsum(mix, axis=1)
    cat_cum[:, -1] = 1.0
    ecom_propensity = rng.beta(2.0, 3.0, n)
    peak_hour = np.clip(rng.normal(13.5, 3.0, n), 6.0, 22.0)
    hour_spread = rng.uniform(2.0, 4.5, n)

    n_cards = 1 + (rng.random(n) < cfg.second_card_prob).astype(np.int64)
    card_offset = np.concatenate(([0], np.cumsum(n_cards)[:-1])).astype(np.int64)
    card_customer = np.repeat(np.arange(n, dtype=np.int64), n_cards)

    n_devices = rng.choice([1, 2, 3], size=n, p=[0.5, 0.35, 0.15]).astype(np.int64)
    device_offset = np.concatenate(([0], np.cumsum(n_devices)[:-1])).astype(np.int64)
    home_ip = np.arange(n, dtype=np.int64)

    # --- merchants: guarantee every (city, card-present category) has at least one merchant,
    # so card-present merchant lookups can never come up empty.
    n_cities = len(cat.CITIES)
    pos_cats = cat.POS_CATEGORIES
    base_city = np.repeat(np.arange(n_cities), pos_cats.shape[0])
    base_cat = np.tile(pos_cats, n_cities)
    n_online = round(cfg.n_merchants * cfg.online_merchant_share)
    ecom_cats = cat.ECOM_CATEGORIES
    n_extra_pos = cfg.n_merchants - base_city.shape[0] - n_online
    if n_extra_pos < 0 or n_online < ecom_cats.shape[0]:
        raise ValueError(
            f"n_merchants={cfg.n_merchants} too small: need at least "
            f"{base_city.shape[0] + ecom_cats.shape[0]} for full city/category coverage"
        )
    pos_w = np.outer(city_p, cat.CAT_POPULARITY * (1.0 - cat.CAT_ECOM_SHARE)).ravel()
    extra = rng.choice(pos_w.shape[0], size=n_extra_pos, p=pos_w / pos_w.sum())
    pos_city = np.concatenate((base_city, extra // n_cat))
    pos_cat = np.concatenate((base_cat, extra % n_cat))

    ecom_w = cat.CAT_POPULARITY[ecom_cats] * cat.CAT_ECOM_SHARE[ecom_cats]
    on_cat = np.concatenate(
        (
            ecom_cats,
            rng.choice(ecom_cats, size=n_online - ecom_cats.shape[0], p=ecom_w / ecom_w.sum()),
        )
    )
    # Online merchants are mostly domestic. Their registered city only sets merchant_country.
    foreign = rng.random(n_online) < 0.08
    on_city = np.where(
        foreign,
        rng.choice(cat.FOREIGN_CITIES, size=n_online),
        rng.choice(cat.DOMESTIC_CITIES, size=n_online),
    )

    m_city = np.concatenate((pos_city, on_city)).astype(np.int64)
    m_cat = np.concatenate((pos_cat, on_cat)).astype(np.int64)
    m_online = np.concatenate((np.zeros(pos_city.shape[0], bool), np.ones(n_online, bool)))
    m_lat = cat.CITY_LAT[m_city] + rng.normal(0, 0.08, m_city.shape[0])
    m_lon = cat.CITY_LON[m_city] + rng.normal(0, 0.08, m_city.shape[0])
    popularity: NDArray[np.float64] = rng.pareto(1.5, size=(int(m_city.shape[0]),)) + 1.0

    pos_ids = np.flatnonzero(~m_online)
    pos_index = {
        k: (pos_ids[ids], cum)
        for k, (ids, cum) in _build_index(
            pos_key(m_city[pos_ids], m_cat[pos_ids]), popularity[pos_ids]
        ).items()
    }
    on_ids = np.flatnonzero(m_online)
    ecom_index = {
        k: (on_ids[ids], cum)
        for k, (ids, cum) in _build_index(m_cat[on_ids], popularity[on_ids]).items()
    }

    return Population(
        n_customers=n,
        home_city=home_city.astype(np.int64),
        home_lat=home_lat,
        home_lon=home_lon,
        issuer_country=cat.CITY_COUNTRY[home_city],
        spend_scale=spend_scale,
        daily_rate=daily_rate,
        cat_cum=cat_cum,
        ecom_propensity=ecom_propensity,
        peak_hour=peak_hour,
        hour_spread=hour_spread,
        card_offset=card_offset,
        n_cards=n_cards,
        device_offset=device_offset,
        n_devices=n_devices,
        device_ids=np.arange(int(n_devices.sum()), dtype=np.int64),
        home_ip=home_ip,
        card_customer=card_customer,
        m_city=m_city,
        m_cat=m_cat,
        m_lat=m_lat,
        m_lon=m_lon,
        m_country=cat.CITY_COUNTRY[m_city],
        m_online=m_online,
        pos_index=pos_index,
        ecom_index=ecom_index,
        next_device_id=int(n_devices.sum()),
        next_ip_id=n,
    )
