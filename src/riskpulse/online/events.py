"""Decode Kafka event payloads into engine inputs, validating against the contracts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from riskpulse.features.engine import LabelIn, TxnIn
from riskpulse.schemas.events import Channel, LabelEvent, TransactionEvent

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MS = timedelta(milliseconds=1)


def epoch_ms(dt: datetime) -> int:
    """Exact integer milliseconds (``timestamp() * 1000`` can round down by one)."""
    return (dt - _EPOCH) // _MS


def txn_in(e: TransactionEvent) -> TxnIn:
    return TxnIn(
        e.txn_id,
        epoch_ms(e.event_ts),
        e.card_id,
        e.merchant_id,
        e.mcc,
        e.amount_cents,
        e.channel == Channel.ECOM,
        e.lat,
        e.lon,
        e.issuer_country,
        e.merchant_country,
        e.device_id,
        e.ip_address,
    )


def decode_txn(value: bytes) -> tuple[TxnIn, TransactionEvent]:
    """Validate a ``txn.raw`` payload. Raises ``pydantic.ValidationError`` if invalid."""
    e = TransactionEvent.model_validate_json(value)
    return txn_in(e), e


def decode_label(value: bytes) -> LabelIn:
    e = LabelEvent.model_validate_json(value)
    return LabelIn(e.txn_id, epoch_ms(e.label_ts), e.card_id, e.merchant_id)
