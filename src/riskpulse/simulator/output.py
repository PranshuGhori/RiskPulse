"""Convert columnar simulator output into Arrow tables that match the event contracts.

The Arrow schemas are the canonical on-disk form of the events in ``riskpulse.schemas``.
The Kafka sink serialises from the same tables, so Parquet and Kafka can't disagree.

**Opaque identifiers.** Device and IP ids are counters internally, and fraud uses its own
id range. Emitting them as counters would leak information: a model could learn that
"device ids above 2^40 are fraud". Every id therefore passes through a seeded 64-bit
bijection (the SplitMix64 finaliser). It produces no collisions and preserves no ordering.
IPs are rendered inside the IPv6 documentation prefix ``2001:db8::/32`` (RFC 3849), so a
synthetic address can never collide with a real one.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from riskpulse.simulator import catalog as cat
from riskpulse.simulator.columns import NO_ID, Txns, format_uuids
from riskpulse.simulator.config import FRAUD_NAMES
from riskpulse.simulator.engine import LabelRows
from riskpulse.simulator.population import Population

TS = pa.timestamp("ms", tz="UTC")

TRANSACTION_SCHEMA = pa.schema(
    [
        ("txn_id", pa.string()),
        ("event_ts", TS),
        ("card_id", pa.string()),
        ("customer_id", pa.string()),
        ("merchant_id", pa.string()),
        ("mcc", pa.int16()),
        ("amount_cents", pa.int64()),
        ("currency", pa.string()),
        ("channel", pa.string()),
        ("lat", pa.float64()),
        ("lon", pa.float64()),
        ("issuer_country", pa.string()),
        ("merchant_country", pa.string()),
        ("device_id", pa.string()),
        ("ip_address", pa.string()),
    ]
)

LABEL_SCHEMA = pa.schema(
    [
        ("txn_id", pa.string()),
        ("card_id", pa.string()),
        ("merchant_id", pa.string()),
        ("label_ts", TS),
        ("is_fraud", pa.bool_()),
        ("source", pa.string()),
    ]
)

TRUTH_SCHEMA = pa.schema(
    [
        ("txn_id", pa.string()),
        ("card_id", pa.string()),
        ("event_ts", TS),
        ("fraud_type", pa.string()),
        ("is_true_fraud", pa.bool_()),
        ("incident_id", pa.int64()),
        ("reported", pa.bool_()),
        ("label_ts", TS),
    ]
)

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _splitmix64(x: NDArray[np.uint64]) -> NDArray[np.uint64]:
    with np.errstate(over="ignore"):
        z = x.copy()
        z ^= z >> np.uint64(30)
        z *= _M1
        z ^= z >> np.uint64(27)
        z *= _M2
        z ^= z >> np.uint64(31)
    return z


def opaque(ids: NDArray[np.int64], salt: int) -> NDArray[np.uint64]:
    return _splitmix64(ids.astype(np.uint64) ^ np.uint64(salt & 0xFFFFFFFFFFFFFFFF))


def _fmt(prefix: str, width: int, ids: NDArray[np.int64]) -> list[str]:
    return np.char.mod(f"{prefix}%0{width}d", ids).astype(str).tolist()  # type: ignore[no-any-return]


def card_ids(cards: NDArray[np.int64]) -> list[str]:
    return _fmt("C", 8, cards)


def _opt(mask: NDArray[np.bool_], values: list[str]) -> list[str | None]:
    return [v if m else None for v, m in zip(values, mask.tolist(), strict=True)]


class Formatter:
    def __init__(self, pop: Population, seed: int) -> None:
        self.pop = pop
        self.device_salt = (seed * 0x9E3779B97F4A7C15 + 1) & 0xFFFFFFFFFFFFFFFF
        self.ip_salt = (seed * 0x9E3779B97F4A7C15 + 2) & 0xFFFFFFFFFFFFFFFF

    def device_ids(self, ids: NDArray[np.int64]) -> list[str]:
        return np.char.mod("D%016x", opaque(ids, self.device_salt)).astype(str).tolist()  # type: ignore[no-any-return]

    def ips(self, ids: NDArray[np.int64]) -> list[str]:
        h = np.char.mod("%016x", opaque(ids, self.ip_salt)).astype(str).tolist()
        return [f"2001:db8:{x[0:4]}:{x[4:8]}:{x[8:12]}:{x[12:16]}:0:1" for x in h]

    def transactions(self, t: Txns) -> pa.Table:
        pop = self.pop
        has_dev = t.device != NO_ID
        has_ip = t.ip != NO_ID
        return pa.Table.from_arrays(
            [
                pa.array(format_uuids(t.id_hi, t.id_lo), pa.string()),
                pa.array(t.ts_ms, pa.int64()).cast(TS),
                pa.array(card_ids(t.card), pa.string()),
                pa.array(_fmt("U", 8, t.customer), pa.string()),
                pa.array(_fmt("M", 6, t.merchant), pa.string()),
                pa.array(cat.CAT_MCC[pop.m_cat[t.merchant]], pa.int16()),
                pa.array(t.amount_cents, pa.int64()),
                pa.array(["USD"] * len(t), pa.string()),
                pa.array(np.where(t.ecom, "ecom", "pos").tolist(), pa.string()),
                pa.array(np.round(t.lat, 5), pa.float64()),
                pa.array(np.round(t.lon, 5), pa.float64()),
                pa.array(np.asarray(cat.COUNTRIES)[pop.issuer_country[t.customer]], pa.string()),
                pa.array(np.asarray(cat.COUNTRIES)[pop.m_country[t.merchant]], pa.string()),
                pa.array(
                    _opt(has_dev, self.device_ids(np.where(has_dev, t.device, 0))), pa.string()
                ),
                pa.array(_opt(has_ip, self.ips(np.where(has_ip, t.ip, 0))), pa.string()),
            ],
            schema=TRANSACTION_SCHEMA,
        )

    @staticmethod
    def labels(rows: LabelRows) -> pa.Table:
        r = rows.take(rows.reported)
        r = r.take(np.lexsort((r.id_lo, r.id_hi, r.label_ts_ms)))
        n = len(r)
        return pa.Table.from_arrays(
            [
                pa.array(format_uuids(r.id_hi, r.id_lo), pa.string()),
                pa.array(card_ids(r.card), pa.string()),
                pa.array(_fmt("M", 6, r.merchant), pa.string()),
                pa.array(r.label_ts_ms, pa.int64()).cast(TS),
                pa.array(np.ones(n, dtype=np.bool_), pa.bool_()),
                pa.array(["chargeback"] * n, pa.string()),
            ],
            schema=LABEL_SCHEMA,
        )

    @staticmethod
    def truth(rows: LabelRows) -> pa.Table:
        r = rows.take(np.lexsort((rows.id_lo, rows.id_hi, rows.txn_ts_ms)))
        return pa.Table.from_arrays(
            [
                pa.array(format_uuids(r.id_hi, r.id_lo), pa.string()),
                pa.array(card_ids(r.card), pa.string()),
                pa.array(r.txn_ts_ms, pa.int64()).cast(TS),
                pa.array([FRAUD_NAMES[int(c)] for c in r.fraud_code], pa.string()),
                pa.array(r.true_fraud, pa.bool_()),
                pa.array(r.incident, pa.int64()),
                pa.array(r.reported, pa.bool_()),
                pa.array(r.label_ts_ms, pa.int64()).cast(TS),
            ],
            schema=TRUTH_SCHEMA,
        )

    def customers(self) -> pa.Table:
        pop = self.pop
        ids = np.arange(pop.n_customers, dtype=np.int64)
        return pa.table(
            {
                "customer_id": _fmt("U", 8, ids),
                "home_city": [cat.CITIES[i].name for i in pop.home_city.tolist()],
                "home_lat": np.round(pop.home_lat, 5),
                "home_lon": np.round(pop.home_lon, 5),
                "issuer_country": np.asarray(cat.COUNTRIES)[pop.issuer_country],
                "n_cards": pop.n_cards,
            }
        )

    def merchants(self) -> pa.Table:
        pop = self.pop
        ids = np.arange(pop.m_city.shape[0], dtype=np.int64)
        return pa.table(
            {
                "merchant_id": _fmt("M", 6, ids),
                "mcc": cat.CAT_MCC[pop.m_cat],
                "category": [cat.CATEGORIES[i].name for i in pop.m_cat.tolist()],
                "city": [cat.CITIES[i].name for i in pop.m_city.tolist()],
                "country": np.asarray(cat.COUNTRIES)[pop.m_country],
                "online": pop.m_online,
                "lat": np.round(pop.m_lat, 5),
                "lon": np.round(pop.m_lon, 5),
            }
        )
