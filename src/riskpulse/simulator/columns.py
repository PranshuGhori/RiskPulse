"""Columnar transaction buffers.

The simulator generates whole days of transactions as NumPy column arrays rather than
Python objects. Turning the arrays into strings and Arrow tables happens once, at output
(see :mod:`riskpulse.simulator.output`). This keeps generation at millions of transactions
per minute.

Transaction ids are random 128-bit UUIDv4 values, stored as two ``uint64`` halves until they
are formatted. They come from dedicated seeded RNG streams, so the same seed always yields
the same ids. Deterministic ids make producer restarts replay-safe: a re-sent event carries
the same ``txn_id`` and is de-duplicated downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import NDArray

NO_ID = -1  # sentinel for "no device / no IP" (card-present transactions)


@dataclass(slots=True)
class Txns:
    id_hi: NDArray[np.uint64]
    id_lo: NDArray[np.uint64]
    ts_ms: NDArray[np.int64]
    customer: NDArray[np.int64]
    card: NDArray[np.int64]
    merchant: NDArray[np.int64]
    amount_cents: NDArray[np.int64]
    ecom: NDArray[np.bool_]
    lat: NDArray[np.float64]
    lon: NDArray[np.float64]
    device: NDArray[np.int64]
    ip: NDArray[np.int64]
    fraud_code: NDArray[np.int8]  # 0 = legitimate; see config.FRAUD_CODES
    incident: NDArray[np.int64]  # NO_ID for legitimate traffic

    def __len__(self) -> int:
        return int(self.ts_ms.shape[0])

    @classmethod
    def empty(cls) -> Txns:
        return cls(**{f.name: np.empty(0, dtype=_DTYPES[f.name]) for f in fields(cls)})

    @classmethod
    def concat(cls, parts: list[Txns]) -> Txns:
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls.empty()
        if len(parts) == 1:
            return parts[0]
        return cls(
            **{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(cls)}
        )

    def take(self, idx: NDArray[np.int64] | NDArray[np.bool_]) -> Txns:
        return Txns(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    def with_ids(self, rng: np.random.Generator) -> Txns:
        hi, lo = random_uuid4_halves(rng, len(self))
        self.id_hi, self.id_lo = hi, lo
        return self

    def sorted(self) -> Txns:
        """Order by event time; the id breaks ties so the order is fully deterministic."""
        return self.take(np.lexsort((self.id_lo, self.id_hi, self.ts_ms)))


_DTYPES: dict[str, type[np.generic]] = {
    "id_hi": np.uint64,
    "id_lo": np.uint64,
    "ts_ms": np.int64,
    "customer": np.int64,
    "card": np.int64,
    "merchant": np.int64,
    "amount_cents": np.int64,
    "ecom": np.bool_,
    "lat": np.float64,
    "lon": np.float64,
    "device": np.int64,
    "ip": np.int64,
    "fraud_code": np.int8,
    "incident": np.int64,
}


def random_uuid4_halves(
    rng: np.random.Generator, n: int
) -> tuple[NDArray[np.uint64], NDArray[np.uint64]]:
    """Draw ``n`` RFC 4122 version-4 UUIDs, returned as (high, low) 64-bit halves."""
    raw = rng.integers(0, 256, size=(n, 16), dtype=np.uint8)
    raw[:, 6] = (raw[:, 6] & 0x0F) | 0x40  # version 4
    raw[:, 8] = (raw[:, 8] & 0x3F) | 0x80  # RFC 4122 variant
    halves = raw.view(">u8").reshape(n, 2)
    return halves[:, 0].astype(np.uint64), halves[:, 1].astype(np.uint64)


def format_uuids(hi: NDArray[np.uint64], lo: NDArray[np.uint64]) -> list[str]:
    hexes = np.char.mod("%016x", hi).astype(str).tolist()
    lows = np.char.mod("%016x", lo).astype(str).tolist()
    return [
        f"{h[:8]}-{h[8:12]}-{h[12:16]}-{lw[:4]}-{lw[4:]}" for h, lw in zip(hexes, lows, strict=True)
    ]
