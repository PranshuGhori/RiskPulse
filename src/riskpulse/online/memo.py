"""The decision memo: what a redelivered transaction re-emits (ADR-0032).

After scoring a batch, and *before* producing its records, the scorer stores one memo per
freshly scored transaction next to its de-dup key (same ``{c:<card>}`` hash slot, same TTL).
On redelivery the T1 script returns the memo with the stored snapshot, and the scorer
re-emits the first decision unchanged: same score, decision, model version, feature vector
and ``scored_at``. Only ``replayed`` differs.

The memo holds only what cannot be recomputed from the T1 snapshot: T0 is a function of the
transaction and T1 of the stored snapshot, so both are bit-identical on redelivery already
(ADR-0006). T2 is re-read on every delivery, so its six values are stored here as the
float32s the model saw.

Layout (little-endian, about 90 bytes): version, score (f64), decision code, latency (us),
T2 staleness (ms, -1 = none), six float32 T2 features, then ``scored_at`` and the model
id as length-prefixed UTF-8.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from riskpulse.features.spec import FEATURES, Tier

T2_COLUMNS: tuple[int, ...] = tuple(i for i, f in enumerate(FEATURES) if f.tier is Tier.T2)
T2_SLICE = slice(T2_COLUMNS[0], T2_COLUMNS[-1] + 1)
if tuple(range(T2_SLICE.start, T2_SLICE.stop)) != T2_COLUMNS:  # pragma: no cover
    raise ImportError("T2 features must be the trailing, contiguous block of the spec")

VERSION = 1
_HEAD = struct.Struct(f"<BdBQq{len(T2_COLUMNS)}f")  # latency u64: never overflows


@dataclass(frozen=True, slots=True)
class Memo:
    score: float
    code: int  # APPROVE / REVIEW / DECLINE
    latency_us: int
    t2_stale_ms: int | None
    t2: tuple[float, ...]  # float32 values, as the model saw them
    scored_at: str  # RFC 3339, exactly as first emitted
    model_version: str

    def encode(self) -> bytes:
        stale = -1 if self.t2_stale_ms is None else self.t2_stale_ms
        head = _HEAD.pack(VERSION, self.score, self.code, self.latency_us, stale, *self.t2)
        return head + _str(self.scored_at) + _str(self.model_version)

    @classmethod
    def decode(cls, raw: bytes) -> Memo:
        if not raw or raw[0] != VERSION:
            raise ValueError(f"unknown decision memo version: {raw[:1]!r}")
        _version, score, code, latency, stale, *t2 = _HEAD.unpack_from(raw)
        pos = _HEAD.size
        scored_at, pos = _read_str(raw, pos)
        model, pos = _read_str(raw, pos)
        if pos != len(raw):
            raise ValueError("trailing bytes in decision memo")
        return cls(score, code, latency, None if stale < 0 else stale, tuple(t2), scored_at, model)


def _str(s: str) -> bytes:
    b = s.encode()
    if len(b) > 255:
        raise ValueError("memo string too long")
    return bytes([len(b)]) + b


def _read_str(raw: bytes, pos: int) -> tuple[str, int]:
    n = raw[pos]
    end = pos + 1 + n
    if end > len(raw):
        raise ValueError("truncated decision memo")
    return raw[pos + 1 : end].decode(), end
