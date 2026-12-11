"""Versioned event contracts for every Kafka topic.

Design rules (see docs/adr/0004-event-contracts.md):

* **Money is integer minor units** (``amount_cents``). Floats cannot represent most decimal
  amounts exactly, and rounding drift in a financial system is a correctness bug.
* **Timestamps are timezone-aware UTC.** Naive datetimes are rejected.
* **Tolerant reader:** consumers ignore unknown fields (``extra="ignore"``), so producers can
  add optional fields without breaking consumers that are already deployed. Removing or
  re-typing a field is a breaking change and requires bumping ``schema_version``.
* Events are immutable (``frozen``). A correction is a new event, never an in-place change.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, Self

import orjson
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1


class Channel(StrEnum):
    POS = "pos"  # card present
    ECOM = "ecom"  # card not present (online)


class Decision(StrEnum):
    APPROVE = "approve"
    REVIEW = "review"
    DECLINE = "decline"


EntityId = Annotated[str, Field(min_length=1, max_length=64)]
CountryCode = Annotated[str, Field(pattern=r"^[A-Z]{2}$")]


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", str_strip_whitespace=True)

    schema_version: int = Field(default=SCHEMA_VERSION, ge=1)

    def to_json(self) -> bytes:
        return orjson.dumps(self.model_dump(mode="json"))

    @classmethod
    def from_json(cls, raw: bytes | str) -> Self:
        return cls.model_validate_json(raw)


class TransactionEvent(_Event):
    """An authorization request: topic ``txn.raw``, keyed by ``card_id``."""

    event_type: Literal["transaction"] = "transaction"
    txn_id: Annotated[str, Field(min_length=36, max_length=36)]
    event_ts: AwareDatetime
    card_id: EntityId
    customer_id: EntityId
    merchant_id: EntityId
    mcc: Annotated[int, Field(ge=0, le=9999)]
    amount_cents: Annotated[int, Field(gt=0)]
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] = "USD"
    channel: Channel
    lat: Annotated[float, Field(ge=-90, le=90)]
    lon: Annotated[float, Field(ge=-180, le=180)]
    issuer_country: CountryCode
    merchant_country: CountryCode
    device_id: EntityId | None = None
    ip_address: str | None = None

    @model_validator(mode="after")
    def _channel_consistency(self) -> Self:
        if self.channel is Channel.ECOM and (self.device_id is None or self.ip_address is None):
            raise ValueError("ecom transactions require device_id and ip_address")
        return self


class LabelEvent(_Event):
    """A delayed fraud label (chargeback), on topic ``txn.labels``, keyed by ``txn_id``.

    Labels arrive days after the transaction. A transaction with no label is only presumed
    legitimate once it has matured past the label-delay window, which is why training and
    monitoring must respect ``label_ts``.
    """

    event_type: Literal["label"] = "label"
    txn_id: Annotated[str, Field(min_length=36, max_length=36)]
    card_id: EntityId
    # Added in schema v1 as an optional field (backward compatible). Chargebacks are filed
    # against a merchant, which enables merchant chargeback-ratio features (ADR-0009).
    merchant_id: EntityId | None = None
    label_ts: AwareDatetime
    is_fraud: bool
    source: Literal["chargeback", "analyst"] = "chargeback"


class ScoredTransaction(_Event):
    """Scoring output on topic ``txn.scored``, keyed by ``txn_id``.

    ``features`` is the exact vector the model saw. Logging it makes retraining free of
    training/serving skew, and it lets any decision be audited later.
    """

    event_type: Literal["scored"] = "scored"
    txn_id: Annotated[str, Field(min_length=36, max_length=36)]
    card_id: EntityId
    event_ts: AwareDatetime
    scored_at: AwareDatetime
    score: Annotated[float, Field(ge=0.0, le=1.0)]
    decision: Decision
    model_version: str
    feature_spec_version: str
    features: list[float]
    degraded: bool = False
    latency_us: Annotated[int, Field(ge=0)]
    # Additive (Phase 3): T2 freshness and replay provenance of this decision (ADR-0016).
    t2_stale_ms: Annotated[int, Field(ge=0)] | None = None  # 0 = the exact snapshot was read
    replayed: bool = False  # T1 returned the snapshot stored at first delivery


def utc_iso(ts: datetime) -> str:
    """Render an aware datetime as RFC 3339 UTC with millisecond precision."""
    return ts.isoformat(timespec="milliseconds").replace("+00:00", "Z")
