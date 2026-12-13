"""T1 card state in Redis: one atomic Lua call per transaction (ADR-0006, ADR-0016).

The Lua script de-duplicates on ``txn_id``, returns the card's pre-transaction quantities
(:class:`~riskpulse.features.engine.T1Snapshot`) and applies the transaction. Python then
computes the features with the *same* function the offline engine uses
(:func:`~riskpulse.features.engine.t1_features`), so only the state transition exists twice.
"""

from __future__ import annotations

import math
import re
from importlib import resources
from typing import Any

from riskpulse.features.engine import T1Snapshot, TxnIn, hour_angle
from riskpulse.features.spec import FEATURE_SPEC_VERSION, PARAMS, FeatureParams
from riskpulse.online import keys

DAY_MS = 86_400_000
SEEN_TTL_MS = DAY_MS  # the safe replay window (ADR-0006)
STATE_TTL_MS = 30 * DAY_MS  # idle cards expire


def render_script(p: FeatureParams = PARAMS) -> str:
    """The Lua source with the spec's constants substituted."""
    src = resources.files("riskpulse.online").joinpath("t1.lua").read_text("utf-8")
    subs = {
        "W10_WIDTH": p.w_card_10m[0], "W10_K": p.w_card_10m[1],
        "W1H_WIDTH": p.w_card_1h[0], "W1H_K": p.w_card_1h[1],
        "W24_WIDTH": p.w_card_24h[0], "W24_K": p.w_card_24h[1],
        "DISTINCT_WINDOW": p.distinct_merchants_window_ms,
        "DISTINCT_CAP": p.distinct_merchants_cap,
        "MERCHANTS_CAP": p.recent_merchants_cap,
        "COUNTRIES_CAP": p.recent_countries_cap,
        "DEVICES_CAP": p.recent_devices_cap,
        "SMALL_CENTS": p.small_amount_cents,
        "PREFIX": keys.prefix(),
    }  # fmt: skip
    for name, value in subs.items():
        src = src.replace("{{" + name + "}}", str(value))
    if re.search(r"\{\{[A-Z0-9_]+\}\}", src):
        raise RuntimeError("unsubstituted placeholder in t1.lua")
    return src


def script_args(t: TxnIn, seen_ttl_ms: int = SEEN_TTL_MS) -> list[Any]:
    """ARGV for one transaction. Floats go as ``repr`` (shortest exact round trip)."""
    angle = hour_angle(t.ts)
    return [
        t.ts,
        t.amount_cents,
        repr(math.log1p(t.amount_cents / 100.0)),
        repr(math.sin(angle)),
        repr(math.cos(angle)),
        repr(float(t.lat)),
        repr(float(t.lon)),
        t.merchant,
        t.merchant_country,
        t.device or "",
        "1" if t.ecom else "0",
        seen_ttl_ms,
        STATE_TTL_MS,
    ]


def script_keys(t: TxnIn, spec: str = FEATURE_SPEC_VERSION) -> list[str]:
    return [
        keys.card_state(t.card, spec),
        keys.seen(t.card, t.txn_id, spec),
        keys.decision(t.card, t.txn_id, spec),
    ]


def parse_reply(reply: list[Any]) -> tuple[T1Snapshot, bool, bytes | None]:
    """Decode the script's reply into (snapshot, was_duplicate, decision memo or None).

    A first delivery returns 23 fields. A duplicate returns 24: the last is the raw decision
    memo (ADR-0032), empty if none was stored.
    """
    memo: bytes | None = None
    if len(reply) == 24 and reply[0] in (b"dup", "dup"):
        raw = reply[23]
        memo = (raw.encode() if isinstance(raw, str) else bytes(raw)) or None
        reply = reply[:23]
    v = [x.decode() if isinstance(x, bytes) else str(x) for x in reply]
    if len(v) != 23 or v[0] not in ("new", "dup"):
        raise ValueError(f"unexpected T1 reply: {v[:3]}... ({len(v)} fields)")
    i = int
    snap = T1Snapshot(
        i(v[1]), i(v[2]), i(v[3]), float(v[4]), float(v[5]), float(v[6]), float(v[7]),
        float(v[8]), float(v[9]), float(v[10]), float(v[11]),
        i(v[12]), i(v[13]), i(v[14]), i(v[15]), i(v[16]), i(v[17]), i(v[18]), i(v[19]),
        v[20] == "1", v[21] == "1", v[22] == "1",
    )  # fmt: skip
    return snap, v[0] == "dup", memo
