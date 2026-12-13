"""Redis key layout for the online feature store (ARCHITECTURE §7, ADR-0016).

Every key starts with the feature-spec version, so a spec change gets a fresh namespace
instead of reading state written under other semantics (the "rebuild" path of ADR-0006).
Card-scoped keys carry the Redis Cluster hash tag ``{c:<card>}``, so the T1 Lua script
touches one slot and the layout works unchanged on a cluster.
"""

from __future__ import annotations

from riskpulse.features.spec import FEATURE_SPEC_VERSION


def prefix(spec: str = FEATURE_SPEC_VERSION) -> str:
    return f"rp:{spec}:"


def card_state(card: str, spec: str = FEATURE_SPEC_VERSION) -> str:
    return f"{prefix(spec)}t1:{{c:{card}}}"


def seen(card: str, txn_id: str, spec: str = FEATURE_SPEC_VERSION) -> str:
    return f"{prefix(spec)}seen:{{c:{card}}}:{txn_id}"


def decision(card: str, txn_id: str, spec: str = FEATURE_SPEC_VERSION) -> str:
    """The decision memo of a scored transaction (ADR-0032); same slot as its de-dup key."""
    return f"{prefix(spec)}dec:{{c:{card}}}:{txn_id}"


# T2 entity kinds: device, IP, merchant, card 7-day window
DEVICE, IP, MERCHANT, CARD7 = "d", "i", "m", "c7"


def t2_entity(kind: str, entity: str, spec: str = FEATURE_SPEC_VERSION) -> str:
    if kind == CARD7:
        return f"{prefix(spec)}t2:c7:{{c:{entity}}}"
    return f"{prefix(spec)}t2:{kind}:{entity}"


def t2_watermark(spec: str = FEATURE_SPEC_VERSION) -> str:
    """Latest snapshot boundary whose entity versions are all published."""
    return f"{prefix(spec)}t2:_wm"
