"""Each fraud scenario must carry the behavioural signature it is designed to have.

If a refactor accidentally erased a signature (for example, card testing stopped being
bursty), the models would silently learn a different problem. These tests stop that.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from riskpulse.geo import haversine_km
from riskpulse.simulator.config import FRAUD_CODES, FraudType
from riskpulse.simulator.engine import Simulator
from tests.helpers import SimRun, tiny_config


def _fraud(run: SimRun, ft: FraudType) -> pa.Table:
    ids = pc.filter(run.truth["txn_id"], pc.equal(run.truth["fraud_type"], ft.value))
    incidents = pc.filter(run.truth["incident_id"], pc.equal(run.truth["fraud_type"], ft.value))
    rows = run.transactions.filter(pc.is_in(run.transactions["txn_id"], ids))
    inc_map = dict(zip(ids.to_pylist(), incidents.to_pylist(), strict=True))
    return rows.append_column(
        "incident", pa.array([inc_map[t] for t in rows["txn_id"].to_pylist()], pa.int64())
    )


def _legit(run: SimRun) -> pa.Table:
    return run.transactions.filter(
        pc.invert(pc.is_in(run.transactions["txn_id"], run.truth["txn_id"]))
    )


def test_card_testing_is_a_burst_of_small_amounts(tiny_run: SimRun) -> None:
    t = _fraud(tiny_run, FraudType.CARD_TESTING)
    amounts = t["amount_cents"].to_numpy()
    assert np.mean(amounts < 500) > 0.6  # mostly sub-$5 probes
    for inc in set(t["incident"].to_pylist()):
        rows = t.filter(pc.equal(t["incident"], inc))
        ts = rows["event_ts"].cast("int64").to_numpy()
        small = rows.filter(pc.less(rows["amount_cents"], 500))
        assert small.num_rows >= 3
        assert np.median(np.diff(np.sort(ts))) < 10 * 60_000  # minutes apart, not days


def test_account_takeover_spends_far_above_customer_norm(tiny_run: SimRun) -> None:
    ato = _fraud(tiny_run, FraudType.ACCOUNT_TAKEOVER)
    legit_median = np.median(_legit(tiny_run)["amount_cents"].to_numpy())
    assert np.median(ato["amount_cents"].to_numpy()) > 5 * legit_median
    assert set(ato["channel"].to_pylist()) == {"ecom"}


def test_ato_and_mimicry_use_devices_never_seen_for_that_customer(tiny_run: SimRun) -> None:
    legit = _legit(tiny_run)
    known = set(zip(legit["customer_id"].to_pylist(), legit["device_id"].to_pylist(), strict=True))
    for ft in (FraudType.ACCOUNT_TAKEOVER, FraudType.MIMICRY):
        t = _fraud(tiny_run, ft)
        pairs = zip(t["customer_id"].to_pylist(), t["device_id"].to_pylist(), strict=True)
        assert not any(p in known for p in pairs), ft


def test_stolen_card_pos_happens_far_from_home(tiny_run: SimRun) -> None:
    t = _fraud(tiny_run, FraudType.STOLEN_CARD_POS)
    pop = tiny_run.sim.pop
    cust = np.array([int(c[1:]) for c in t["customer_id"].to_pylist()], dtype=np.int64)
    assert cust.shape[0] > 0
    dist = haversine_km(
        pop.home_lat[cust], pop.home_lon[cust], t["lat"].to_numpy(), t["lon"].to_numpy()
    )
    assert set(t["channel"].to_pylist()) == {"pos"}
    assert np.median(dist) > 300


def test_fraud_ring_devices_are_shared_across_many_cards() -> None:
    # The shared tiny run has only ~2 ring incidents, too few to show sharing; boost them.
    run = SimRun(tiny_config(fraud_ring={"rings_per_100k": 50, "rate_per_10k": 20.0}))
    ring = _fraud(run, FraudType.FRAUD_RING)
    legit = _legit(run)

    def cards_per_device(t: pa.Table) -> list[int]:
        g = (
            t.filter(pc.is_valid(t["device_id"]))
            .group_by("device_id")
            .aggregate([("card_id", "count_distinct")])
        )
        return g["card_id_count_distinct"].to_pylist()

    assert max(cards_per_device(ring)) >= 3
    assert np.percentile(cards_per_device(legit), 99) <= 2


def test_mimicry_stays_in_the_victims_home_area(tiny_run: SimRun) -> None:
    t = _fraud(tiny_run, FraudType.MIMICRY)
    pop = tiny_run.sim.pop
    cust = np.array([int(c[1:]) for c in t["customer_id"].to_pylist()], dtype=np.int64)
    assert cust.shape[0] > 0
    dist = haversine_km(
        pop.home_lat[cust], pop.home_lon[cust], t["lat"].to_numpy(), t["lon"].to_numpy()
    )
    assert np.max(dist) < 50


def test_legitimate_device_novelty_exists(tiny_run: SimRun) -> None:
    """Legitimate traffic must also show new devices; otherwise 'new device' leaks the label."""
    legit = _legit(tiny_run).filter(pc.equal(_legit(tiny_run)["channel"], "ecom"))
    seen: set[tuple[str, str]] = set()
    first_seen_after_day_one = 0
    cutoff = tiny_run.sim.start_ms + 86_400_000
    for cust, dev, ts in zip(
        legit["customer_id"].to_pylist(),
        legit["device_id"].to_pylist(),
        legit["event_ts"].cast("int64").to_pylist(),
        strict=True,
    ):
        if (cust, dev) not in seen:
            seen.add((cust, dev))
            first_seen_after_day_one += ts > cutoff
    assert first_seen_after_day_one > 50


def test_scenario_can_be_disabled_and_activated_later() -> None:
    cfg = tiny_config(
        days=6,
        scenarios={"mimicry": {"rate_per_10k": 30.0, "active_from_day": 3}},
    )
    sim = Simulator(cfg)
    code = FRAUD_CODES[FraudType.MIMICRY]
    per_day = [int((d.txns.fraud_code == code).sum()) for d in sim.run()]
    assert per_day[:3] == [0, 0, 0]
    assert sum(per_day[3:]) > 0
