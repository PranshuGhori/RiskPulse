from __future__ import annotations

import numpy as np
import pytest

from riskpulse.simulator import catalog as cat
from riskpulse.simulator.config import PopulationConfig
from riskpulse.simulator.population import build_population, pick_from_groups, pos_key


def _pop(n_customers: int = 1000, n_merchants: int = 1000):  # type: ignore[no-untyped-def]
    return build_population(
        PopulationConfig(n_customers=n_customers, n_merchants=n_merchants),
        np.random.default_rng(0),
    )


def test_every_city_has_every_card_present_category() -> None:
    pop = _pop()
    for city in range(len(cat.CITIES)):
        for c in cat.POS_CATEGORIES.tolist():
            assert int(pos_key(np.array([city]), np.array([c]))[0]) in pop.pos_index


def test_every_online_category_has_merchants() -> None:
    pop = _pop()
    assert set(cat.ECOM_CATEGORIES.tolist()) <= set(pop.ecom_index)


def test_too_few_merchants_is_rejected() -> None:
    with pytest.raises(ValueError, match="too small"):
        _pop(n_merchants=200)


def test_cards_and_devices_partition_cleanly() -> None:
    pop = _pop()
    assert pop.card_customer.shape[0] == pop.n_cards.sum()
    assert np.all(pop.card_customer[pop.card_offset] == np.arange(pop.n_customers))
    assert pop.next_device_id == pop.n_devices.sum()


def test_pick_from_groups_respects_group_membership() -> None:
    pop = _pop()
    rng = np.random.default_rng(1)
    keys = np.repeat(np.array(sorted(pop.ecom_index)), 50)
    picked = pick_from_groups(pop.ecom_index, keys, rng)
    assert np.all(pop.m_cat[picked] == keys)
    assert np.all(pop.m_online[picked])
