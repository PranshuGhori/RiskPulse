from __future__ import annotations

from datetime import UTC, datetime

import orjson
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from riskpulse.schemas.events import (
    Channel,
    Decision,
    LabelEvent,
    ScoredTransaction,
    TransactionEvent,
    utc_iso,
)

TXN = {
    "txn_id": "1425ce2d-6678-4435-bf1c-68d7d815d47d",
    "event_ts": "2026-01-11T00:02:32.045Z",
    "card_id": "C00002855",
    "customer_id": "U00002368",
    "merchant_id": "M001178",
    "mcc": 5815,
    "amount_cents": 720,
    "channel": "ecom",
    "lat": 39.99,
    "lon": -75.07,
    "issuer_country": "US",
    "merchant_country": "US",
    "device_id": "D03f972a30b7cfa6f",
    "ip_address": "2001:db8:52f8:e4c7:e250:057d:0:1",
}


def test_valid_transaction_round_trips() -> None:
    evt = TransactionEvent.model_validate(TXN)
    assert evt.channel is Channel.ECOM
    assert evt.event_ts.tzinfo is not None
    assert TransactionEvent.from_json(evt.to_json()) == evt


def test_unknown_fields_are_ignored_for_forward_compatibility() -> None:
    evt = TransactionEvent.model_validate({**TXN, "added_in_v2": "x"})
    assert not hasattr(evt, "added_in_v2")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("amount_cents", 0),
        ("amount_cents", -5),
        ("mcc", 10_000),
        ("lat", 91.0),
        ("issuer_country", "usa"),
        ("currency", "usd"),
        ("txn_id", "short"),
        ("event_ts", "2026-01-11T00:02:32"),  # naive timestamps are rejected
    ],
)
def test_invalid_transactions_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        TransactionEvent.model_validate({**TXN, field: value})


def test_ecom_requires_device_and_ip() -> None:
    with pytest.raises(ValidationError, match="ecom transactions require"):
        TransactionEvent.model_validate({**TXN, "device_id": None})


def test_pos_without_device_is_valid() -> None:
    evt = TransactionEvent.model_validate(
        {**TXN, "channel": "pos", "device_id": None, "ip_address": None}
    )
    assert evt.device_id is None


def test_events_are_immutable() -> None:
    evt = TransactionEvent.model_validate(TXN)
    with pytest.raises(ValidationError):
        evt.amount_cents = 1  # type: ignore[misc]


def test_label_event() -> None:
    lbl = LabelEvent.model_validate(
        {"txn_id": TXN["txn_id"], "card_id": "C1", "label_ts": "2026-01-15T00:00:00Z",
         "is_fraud": True}
    )  # fmt: skip
    assert lbl.source == "chargeback"
    assert orjson.loads(lbl.to_json())["event_type"] == "label"


def test_scored_transaction_bounds() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    base = {
        "txn_id": TXN["txn_id"], "card_id": "C1", "event_ts": now, "scored_at": now,
        "score": 0.5, "decision": "review", "model_version": "m1", "feature_spec_version": "f1",
        "features": [0.1, 0.2], "latency_us": 120,
    }  # fmt: skip
    assert ScoredTransaction.model_validate(base).decision is Decision.REVIEW
    with pytest.raises(ValidationError):
        ScoredTransaction.model_validate({**base, "score": 1.5})


@given(st.integers(min_value=1, max_value=10**12))
def test_amount_round_trip_is_exact(cents: int) -> None:
    """Integer cents survive JSON serialisation exactly; floats would not."""
    evt = TransactionEvent.model_validate({**TXN, "amount_cents": cents})
    assert TransactionEvent.from_json(evt.to_json()).amount_cents == cents


def test_utc_iso() -> None:
    assert utc_iso(datetime(2026, 1, 2, 3, 4, 5, 6000, tzinfo=UTC)) == "2026-01-02T03:04:05.006Z"
