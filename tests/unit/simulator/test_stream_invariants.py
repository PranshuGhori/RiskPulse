"""Invariants every simulated stream must satisfy, whatever the config."""

from __future__ import annotations

import re

import numpy as np
import pyarrow.compute as pc
import pytest

from riskpulse.schemas.events import LabelEvent, TransactionEvent
from riskpulse.simulator.config import FRAUD_CODES, FraudType
from riskpulse.simulator.sinks.kafka import _label_records, _txn_records
from tests.helpers import SimRun

UUID4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def test_event_time_is_globally_ordered(tiny_run: SimRun) -> None:
    ts = tiny_run.transactions.column("event_ts").cast("int64").to_numpy()
    assert np.all(np.diff(ts) >= 0)


def test_events_fall_within_their_day(tiny_run: SimRun) -> None:
    for day in tiny_run.days:
        start = tiny_run.sim.start_ms + day.day * 86_400_000
        assert np.all((day.txns.ts_ms >= start) & (day.txns.ts_ms < start + 86_400_000))


def test_txn_ids_unique_uuid4(tiny_run: SimRun) -> None:
    ids = tiny_run.transactions.column("txn_id").to_pylist()
    assert len(ids) == len(set(ids))
    assert all(UUID4.match(i) for i in ids[:5000])


def test_channel_field_consistency(tiny_run: SimRun) -> None:
    t = tiny_run.transactions
    ecom = pc.equal(t["channel"], "ecom")
    assert pc.all(pc.is_valid(pc.filter(t["device_id"], ecom))).as_py()
    assert pc.all(pc.is_valid(pc.filter(t["ip_address"], ecom))).as_py()
    pos = pc.invert(ecom)
    assert pc.all(pc.is_null(pc.filter(t["device_id"], pos))).as_py()
    assert pc.min(t["amount_cents"]).as_py() > 0


def test_ips_are_in_documentation_prefix(tiny_run: SimRun) -> None:
    ips = [ip for ip in tiny_run.transactions.column("ip_address").to_pylist() if ip]
    assert all(ip.startswith("2001:db8:") for ip in ips)


def test_every_label_refers_to_an_emitted_transaction_and_follows_it(tiny_run: SimRun) -> None:
    txn_ts = dict(
        zip(
            tiny_run.transactions.column("txn_id").to_pylist(),
            tiny_run.transactions.column("event_ts").cast("int64").to_pylist(),
            strict=True,
        )
    )
    truth = tiny_run.truth
    for tid, lts in zip(
        truth.column("txn_id").to_pylist(),
        truth.column("label_ts").cast("int64").to_pylist(),
        strict=True,
    ):
        assert tid in txn_ts
        assert lts > txn_ts[tid]


def test_fraud_rate_in_plausible_band(tiny_run: SimRun) -> None:
    n = tiny_run.transactions.num_rows
    true_fraud = pc.sum(pc.cast(tiny_run.truth["is_true_fraud"], "int64")).as_py()
    assert 0.001 < true_fraud / n < 0.01, f"fraud rate {true_fraud / n:.4%}"


def test_all_scenarios_present(tiny_run: SimRun) -> None:
    seen = set(tiny_run.truth.column("fraud_type").to_pylist())
    expected = {ft.value for ft in FraudType} - {FraudType.FRIENDLY_FRAUD.value}
    assert expected <= seen


def test_labels_subset_of_truth_and_only_reported(tiny_run: SimRun) -> None:
    reported = pc.filter(tiny_run.truth["txn_id"], tiny_run.truth["reported"]).to_pylist()
    assert sorted(reported) == sorted(tiny_run.labels.column("txn_id").to_pylist())


def test_incident_shares_one_label_timestamp(tiny_run: SimRun) -> None:
    by_incident: dict[int, set[int]] = {}
    truth = tiny_run.truth
    for inc, lts in zip(
        truth.column("incident_id").to_pylist(),
        truth.column("label_ts").cast("int64").to_pylist(),
        strict=True,
    ):
        if inc >= 0:
            by_incident.setdefault(inc, set()).add(lts)
    assert by_incident
    assert all(len(v) == 1 for v in by_incident.values())


@pytest.mark.parametrize("limit", [2000])
def test_kafka_payloads_satisfy_event_contracts(tiny_run: SimRun, limit: int) -> None:
    """Contract test: the bytes the producer sends parse as the published schemas."""
    table = tiny_run.transactions.slice(0, limit)
    for _ts, key, value in _txn_records(table):
        evt = TransactionEvent.from_json(value)
        assert key == evt.card_id.encode()
    for _ts, key, value in _label_records(tiny_run.labels):
        lbl = LabelEvent.from_json(value)
        assert key == lbl.txn_id.encode()


def test_fraud_codes_cover_enum() -> None:
    assert sorted(FRAUD_CODES.values()) == list(range(1, len(FraudType) + 1))
