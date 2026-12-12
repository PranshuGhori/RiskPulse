"""Entity-partitioned feature computation: the plan the Spark backfill executes (ADR-0023).

Every feature column of a transaction is a function of the events of exactly one entity,
in canonical order:

=========  ==========================================  =====================================
entity     events                                      columns
=========  ==========================================  =====================================
card       the card's transactions                     T0, T1, ``card_log_count_7d``,
                                                       ``card_log_amount_7d``
merchant   the merchant's transactions and labels      ``merchant_log_count_1h``,
                                                       ``merchant_cb_rate_30d``
device     transactions with that device               ``device_cards_24h``
ip         transactions from that IP                   ``ip_cards_24h``
=========  ==========================================  =====================================

T1 is sequential per card. Every T2 query depends only on the *set* of the queried entity's
events with timestamp at or before the snapshot anchor (:class:`~riskpulse.features.engine.
T2State`). So the stream can be split by entity, each group replayed independently, and
the columns joined back on ``txn_id``.

Each group is replayed by the **reference engine itself** (:class:`FeatureEngine`), and
the columns go through the same transforms. Results are therefore bit-identical to
:func:`~riskpulse.features.backfill.backfill` by construction rather than by tolerance, and
a parity test checks that on every row. Nothing about the features is implemented twice.

The functions here take and return pandas frames, so the same code runs under Spark's
``applyInPandas`` and under :func:`replay_partitioned` (one process, for tests).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from riskpulse.features.engine import FeatureEngine, LabelIn, TxnIn, t2_features
from riskpulse.features.spec import FEATURE_NAMES, PARAMS, FeatureParams, Tier, names_for

T0_T1 = names_for(Tier.T0, Tier.T1)
CARD_T2 = ("card_log_count_7d", "card_log_amount_7d")
MERCHANT_COLS = ("merchant_log_count_1h", "merchant_cb_rate_30d")
DEVICE_COLS = ("device_cards_24h",)
IP_COLS = ("ip_cards_24h",)
CARD_COLS = (*T0_T1, *CARD_T2)

# Input columns of a transaction group (milliseconds since the epoch; channel as a flag).
TXN_COLUMNS = (
    "txn_id", "ts", "card_id", "merchant_id", "mcc", "amount_cents", "ecom", "lat", "lon",
    "issuer_country", "merchant_country", "device_id", "ip_address",
)  # fmt: skip
_T2_OFFSET = len(T0_T1)
_T2_NAMES = FEATURE_NAMES[_T2_OFFSET:]

if set(CARD_COLS + MERCHANT_COLS + DEVICE_COLS + IP_COLS) != set(FEATURE_NAMES) or len(
    CARD_COLS + MERCHANT_COLS + DEVICE_COLS + IP_COLS
) != len(FEATURE_NAMES):  # pragma: no cover - guards spec/plan drift at import
    raise ImportError("the partition plan must own every feature exactly once")


def _str_or_none(x: Any) -> str | None:
    return x if isinstance(x, str) else None  # pandas 3 represents a missing string as NaN


def _txns(df: pd.DataFrame) -> list[TxnIn]:
    """A group's transactions in canonical order (event time, then txn_id)."""
    df = df.sort_values(["ts", "txn_id"], kind="stable")
    cols = [df[c].tolist() for c in TXN_COLUMNS]
    return [
        TxnIn(
            tid,
            int(ts),
            card,
            merchant,
            int(mcc),
            int(amt),
            bool(ecom),
            float(lat),
            float(lon),
            icty,
            mcty,
            _str_or_none(dev),
            _str_or_none(ip),
        )
        for tid, ts, card, merchant, mcc, amt, ecom, lat, lon, icty, mcty, dev, ip in zip(
            *cols, strict=True
        )
    ]


def _frame(ids: list[str], rows: np.ndarray, names: Iterable[str]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=list(names))
    out.insert(0, "txn_id", pd.Series(ids, dtype=object))
    return out


def card_group(df: pd.DataFrame, params: FeatureParams = PARAMS) -> pd.DataFrame:
    """T0, T1 and the card's 7-day T2 columns, from one card's transactions."""
    eng = FeatureEngine(params, dedupe_ttl_ms=None)
    txns = _txns(df)
    rows = np.empty((len(txns), len(FEATURE_NAMES)), dtype=np.float32)
    for i, t in enumerate(txns):
        rows[i] = eng.on_transaction(t)
    keep = [FEATURE_NAMES.index(c) for c in CARD_COLS]
    return _frame([t.txn_id for t in txns], rows[:, keep], CARD_COLS)


def _t2_group(
    txns: list[TxnIn], labels: list[LabelIn], cols: tuple[str, ...], params: FeatureParams
) -> pd.DataFrame:
    eng = FeatureEngine(params, dedupe_ttl_ms=None)
    for lab in labels:  # sorted; the engine applies each once ts <= the snapshot anchor
        eng.on_label(lab)
    rows = np.empty((len(txns), len(_T2_NAMES)), dtype=np.float32)
    for i, t in enumerate(txns):
        rows[i] = t2_features(eng.on_transaction_t2(t), params)
    keep = [_T2_NAMES.index(c) for c in cols]
    return _frame([t.txn_id for t in txns], rows[:, keep], cols)


def merchant_group(
    txns: pd.DataFrame, labels: pd.DataFrame, params: FeatureParams = PARAMS
) -> pd.DataFrame:
    """The merchant's T2 columns, from its transactions and the labels reported on them."""
    lab = labels.sort_values(["label_ts", "txn_id"], kind="stable")
    label_in = [
        LabelIn(tid, int(ts), card, _str_or_none(m))
        for tid, ts, card, m in zip(
            lab["txn_id"].tolist(),
            lab["label_ts"].tolist(),
            lab["card_id"].tolist(),
            lab["merchant_id"].tolist(),
            strict=True,
        )
    ]
    return _t2_group(_txns(txns), label_in, MERCHANT_COLS, params)


def device_group(df: pd.DataFrame, params: FeatureParams = PARAMS) -> pd.DataFrame:
    return _t2_group(_txns(df), [], DEVICE_COLS, params)


def ip_group(df: pd.DataFrame, params: FeatureParams = PARAMS) -> pd.DataFrame:
    return _t2_group(_txns(df), [], IP_COLS, params)


def replay_partitioned(
    txns: pd.DataFrame, labels: pd.DataFrame, params: FeatureParams = PARAMS
) -> pd.DataFrame:
    """Run the plan in one process: ``txn_id`` plus every feature, in canonical order.

    The executable statement of the plan, used by tests to check the decomposition
    without a JVM. Spark (``spark_backfill``) runs the same group functions.
    """

    def by(key: str, fn: Callable[[pd.DataFrame, FeatureParams], pd.DataFrame]) -> pd.DataFrame:
        sub = (
            txns[txns[key].map(_str_or_none).notna()]
            if key in ("device_id", "ip_address")
            else txns
        )
        parts = [fn(g, params) for _, g in sub.groupby(key, sort=False)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["txn_id"])

    # Not dict(groupby): dict() would call GroupBy.keys, which is the grouping key string.
    labels_by_merchant = {m: g for m, g in labels.groupby("merchant_id", sort=False)}  # noqa: C416
    empty = labels.iloc[0:0]
    merchant = pd.concat(
        [
            merchant_group(g, labels_by_merchant.get(m, empty), params)
            for m, g in txns.groupby("merchant_id", sort=False)
        ],
        ignore_index=True,
    )
    out = by("card_id", card_group)
    out = out.merge(merchant, on="txn_id", how="left", validate="one_to_one")
    for key, cols, fn in (
        ("device_id", DEVICE_COLS, device_group),
        ("ip_address", IP_COLS, ip_group),
    ):
        part = by(key, fn)
        out = out.merge(part, on="txn_id", how="left", validate="one_to_one")
        out[list(cols)] = out[list(cols)].fillna(0.0).astype(np.float32)  # no device: 0
    order = txns.sort_values(["ts", "txn_id"], kind="stable")["txn_id"]
    out = out.set_index("txn_id").loc[order.tolist()].reset_index()
    return out[["txn_id", *FEATURE_NAMES]]


def load_inputs(dataset: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A simulator dataset's transactions and labels as the group functions take them."""
    from riskpulse.features.backfill import _read_dir  # noqa: PLC0415

    t = _read_dir(dataset / "transactions")
    txns = pd.DataFrame(
        {
            "txn_id": t.column("txn_id").to_pylist(),
            "ts": pc.cast(t.column("event_ts"), pa.int64()).to_numpy(),
            "card_id": t.column("card_id").to_pylist(),
            "merchant_id": t.column("merchant_id").to_pylist(),
            "mcc": t.column("mcc").to_numpy(),
            "amount_cents": t.column("amount_cents").to_numpy(),
            "ecom": pc.equal(t.column("channel"), "ecom").to_numpy(),
            "lat": t.column("lat").to_numpy(),
            "lon": t.column("lon").to_numpy(),
            "issuer_country": t.column("issuer_country").to_pylist(),
            "merchant_country": t.column("merchant_country").to_pylist(),
            "device_id": pd.Series(t.column("device_id").to_pylist(), dtype=object),
            "ip_address": pd.Series(t.column("ip_address").to_pylist(), dtype=object),
        }
    )
    lab = _read_dir(dataset / "labels")
    labels = pd.DataFrame(
        {
            "txn_id": lab.column("txn_id").to_pylist(),
            "label_ts": pc.cast(lab.column("label_ts"), pa.int64()).to_numpy(),
            "card_id": lab.column("card_id").to_pylist(),
            "merchant_id": pd.Series(lab.column("merchant_id").to_pylist(), dtype=object),
        }
    )
    return txns, labels
