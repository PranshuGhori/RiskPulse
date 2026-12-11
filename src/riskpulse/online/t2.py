"""T2 snapshot aggregation (ADR-0016).

The aggregator consumes transactions and labels, applies them to the *same*
:class:`~riskpulse.features.engine.T2State` the reference engine uses, and publishes
**snapshots** on the event-time grid of the feature spec: snapshot ``B`` holds every event
with timestamp ``< B``, with windows anchored at ``B - 1``. A transaction at ``t`` reads
snapshot ``B(t) = t2_snapshot(t)``. That is exactly the offline definition, so a served T2
value equals the backfilled one whenever the snapshot was published in time.

What is stored: for each entity (device, IP, merchant, card 7-day window), a short list of
*versions* ``(B, values)``. A new version is written only when the entity's value changes,
either because an event touched it or because data left one of its windows (an expiry
timer fires on the first boundary where that happens). The reader picks the newest version
with ``B_v <= B(t)``; because no version was written in between, the value at ``B(t)`` is
the same. Versions older than the retention horizon are dropped, which bounds memory and
bounds how far a lagging scorer can still read exactly.

The watermark key records the newest boundary whose versions are all written. Readers fetch
it *before* the entity keys, so "published" is never over-claimed.
"""

from __future__ import annotations

import bisect
import heapq
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import orjson

from riskpulse.features.engine import BucketWindow, LabelIn, T2State, T2Values, TxnIn
from riskpulse.features.spec import FEATURE_SPEC_VERSION, PARAMS, FeatureParams, t2_snapshot
from riskpulse.online import keys

Entity = tuple[str, str]  # (kind, id)
Values = tuple[int, ...]

ENTITY_TTL_MS = 35 * 86_400_000  # longer than the longest window (30 d)


@dataclass(slots=True)
class Versions:
    first: int  # boundary of the first version ever written (reads before it: entity absent)
    items: list[tuple[int, Values]] = field(default_factory=list)  # ascending boundaries

    def encode(self) -> bytes:
        return orjson.dumps({"f": self.first, "v": [[b, *v] for b, v in self.items]})

    @staticmethod
    def decode(raw: bytes) -> Versions:
        d = orjson.loads(raw)
        return Versions(d["f"], [(row[0], tuple(row[1:])) for row in d["v"]])


def _ceil_to(x: int, period: int) -> int:
    return -(-x // period) * period


def _window_expiry(w: BucketWindow, ref: int, period: int) -> int | None:
    """First boundary at which some bucket now inside the window drops out of it."""
    cur = ref // w.width
    inside = [b for b in w.buckets if cur - w.k < b <= cur]
    if not inside:
        return None
    # bucket b leaves when floor((B - 1) / width) >= b + k, i.e. B >= (b + k) * width + 1
    return _ceil_to((min(inside) + w.k) * w.width + 1, period)


class T2Aggregator:
    """Event-time snapshot aggregator. Pure logic: returns writes, does no I/O."""

    def __init__(
        self,
        params: FeatureParams = PARAMS,
        retention_ms: int | None = 15 * 60_000,
        spec: str = FEATURE_SPEC_VERSION,
    ) -> None:
        self.p = params
        self.period = params.t2_period_ms
        self.retention_ms = retention_ms
        self.spec = spec
        self.state = T2State(params)
        self._heap: list[tuple[int, int, TxnIn | LabelIn]] = []
        self._seq = 0  # tie-breaker keeps heap order stable (and picklable)
        self._timers: dict[int, set[Entity]] = {}
        self._late_touched: set[Entity] = set()
        self.versions: dict[Entity, Versions] = {}
        self.published: int | None = None  # newest boundary fully published
        self.late_events = 0
        self.applied_events = 0

    # ------------------------------------------------------------------ input
    def add(self, event: TxnIn | LabelIn) -> None:
        if self.published is not None and event.ts < self.published:
            # Belongs to a snapshot already published: apply to the next one and count it.
            # The reference would have included it earlier, so this is a visible deviation.
            self.late_events += 1
            self._apply(event, self._late_touched)
            return
        self._seq += 1
        heapq.heappush(self._heap, (event.ts, self._seq, event))

    def _apply(self, e: TxnIn | LabelIn, touched: set[Entity]) -> None:
        self.applied_events += 1
        if isinstance(e, TxnIn):
            self.state.apply_txn(e)
            if e.device is not None:
                touched.add((keys.DEVICE, e.device))
            if e.ip is not None:
                touched.add((keys.IP, e.ip))
            touched.add((keys.MERCHANT, e.merchant))
            touched.add((keys.CARD7, e.card))
        elif e.merchant is not None:
            self.state.apply_label(e)
            touched.add((keys.MERCHANT, e.merchant))

    # ------------------------------------------------------------------ evaluation
    def _value(self, ent: Entity, ref: int) -> tuple[Values | None, int | None]:
        """(value at anchor ref, next boundary at which it can change by expiry)."""
        kind, eid = ent
        s, p, period = self.state, self.p, self.period
        if kind in (keys.DEVICE, keys.IP):
            table = s.devices if kind == keys.DEVICE else s.ips
            n = s.distinct_cards(table, eid, ref)
            cards = table.get(eid)
            nxt = None
            if cards:
                nxt = _ceil_to(min(cards.values()) + p.entity_distinct_window_ms + 1, period)
            return (n,), nxt
        if kind == keys.MERCHANT:
            m = s.merchants.get(eid)
            if m is None:
                return None, None
            counts = s.merchant_counts(eid, ref)
            exp = [_window_expiry(w, ref, period) for w in (m.w1h, m.txn30, m.cb30)]
            return counts, min((x for x in exp if x is not None), default=None)
        w = s.card7.get(eid)
        if w is None:
            return None, None
        return s.card_7d(eid, ref), _window_expiry(w, ref, period)

    def _publish_boundary(self, b: int, writes: dict[str, bytes]) -> None:
        touched = self._late_touched
        self._late_touched = set()
        while self._heap and self._heap[0][0] < b:
            _, _, e = heapq.heappop(self._heap)
            self._apply(e, touched)
        touched |= self._timers.pop(b, set())
        ref = b - 1
        for ent in touched:
            value, nxt = self._value(ent, ref)
            if nxt is not None:
                self._timers.setdefault(max(nxt, b + self.period), set()).add(ent)
            if value is None:
                continue
            v = self.versions.get(ent)
            if v is None:
                v = self.versions[ent] = Versions(b)
            elif v.items and v.items[-1][1] == value:
                continue
            v.items.append((b, value))
            self._prune(v, b)
            writes[keys.t2_entity(ent[0], ent[1], self.spec)] = v.encode()

    def _prune(self, v: Versions, b: int) -> None:
        if self.retention_ms is None:
            return
        cutoff = b - self.retention_ms
        # keep every version newer than the cutoff, plus the newest one at or before it
        k = bisect.bisect_right([x[0] for x in v.items], cutoff)
        if k > 1:
            del v.items[: k - 1]

    def advance(self, watermark_ms: int) -> tuple[dict[str, bytes], int | None]:
        """Publish every boundary ``B <= watermark + 1``. Returns (writes, new watermark).

        ``watermark_ms`` promises that every event with ``ts <= watermark_ms`` has been
        passed to :meth:`add`. Only boundaries with events or timers do work.
        """
        target = ((watermark_ms + 1) // self.period) * self.period
        writes: dict[str, bytes] = {}
        if self.published is not None and target <= self.published:
            return writes, None
        while True:
            nxt_event = (self._heap[0][0] // self.period + 1) * self.period if self._heap else None
            nxt_timer = min(self._timers) if self._timers else None
            nxt_late = (self.published or 0) + self.period if self._late_touched else None
            cands = [x for x in (nxt_event, nxt_timer, nxt_late) if x is not None]
            if not cands or min(cands) > target:
                break
            self._publish_boundary(min(cands), writes)
        self.published = target
        return writes, target

    def pending(self) -> int:
        return len(self._heap)


# ---------------------------------------------------------------------- reading
@dataclass(frozen=True, slots=True)
class T2Read:
    values: T2Values
    exact: bool  # equals the reference value for this transaction
    stale_ms: int  # event-time distance between the needed and the published snapshot
    overrun: bool  # the needed version was already pruned (scorer too far behind)


def _pick(raw: bytes | None, need: int) -> tuple[Values | None, bool]:
    """(value at boundary ``need``, overrun). ``None`` value means the entity is absent."""
    if raw is None:
        return None, False
    v = Versions.decode(raw)
    if need < v.first:
        return None, False
    idx = bisect.bisect_right([b for b, _ in v.items], need)
    if idx == 0:  # needed version was pruned: return the oldest we have, flagged
        return v.items[0][1], True
    return v.items[idx - 1][1], False


def entity_keys(t: TxnIn, spec: str = FEATURE_SPEC_VERSION) -> list[str]:
    """Keys a transaction's T2 read needs, in a fixed order (see :func:`assemble`)."""
    return [
        keys.t2_entity(keys.DEVICE, t.device, spec) if t.device else "",
        keys.t2_entity(keys.IP, t.ip, spec) if t.ip else "",
        keys.t2_entity(keys.MERCHANT, t.merchant, spec),
        keys.t2_entity(keys.CARD7, t.card, spec),
    ]


def assemble(t: TxnIn, wm: int | None, raws: Iterable[bytes | None]) -> T2Read:
    need = t2_snapshot(t.ts)
    dev, ip, mer, c7 = (_pick(r, need) for r in raws)
    m = mer[0]
    values = T2Values(
        dev[0][0] if dev[0] else 0,
        ip[0][0] if ip[0] else 0,
        m[0] if m else None,
        m[1] if m else None,
        m[2] if m else None,
        c7[0][0] if c7[0] else 0,
        c7[0][1] if c7[0] else 0,
    )
    overrun = dev[1] or ip[1] or mer[1] or c7[1]
    stale = max(0, need - wm) if wm is not None else need
    return T2Read(values, stale == 0 and not overrun, stale, overrun)


def decode_watermark(raw: Any) -> int | None:
    return int(raw) if raw is not None else None
