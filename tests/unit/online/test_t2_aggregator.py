"""T2 snapshot aggregator against the reference engine, without Redis (ADR-0016).

The aggregator's published versions are read back through the same ``assemble`` function
the scorer uses, with an in-memory dict standing in for Redis. The T2 part of every
transaction's features must equal the reference engine's exactly.
"""

from __future__ import annotations

import pickle
import random

import pytest

from riskpulse.features.engine import FeatureEngine, LabelIn, TxnIn, t2_features
from riskpulse.features.spec import FEATURE_INDEX, PARAMS, Tier, names_for, t2_snapshot
from riskpulse.online import t2
from tests.helpers import SimRun, canonical_events, tiny_config

T2_COLS = [FEATURE_INDEX[n] for n in names_for(Tier.T2)]


@pytest.fixture(scope="module")
def stream() -> tuple[list[TxnIn], list[LabelIn]]:
    txns, labels = canonical_events(SimRun(tiny_config(days=6)))
    return txns, labels


def _merged(txns: list[TxnIn], labels: list[LabelIn]) -> list[TxnIn | LabelIn]:
    return sorted([*txns, *labels], key=lambda e: e.ts)


def _reference_t2(txns: list[TxnIn], labels: list[LabelIn]) -> list[tuple[float, ...]]:
    eng = FeatureEngine(dedupe_ttl_ms=None)
    out, li = [], 0
    for t in txns:
        while li < len(labels) and labels[li].ts <= t.ts:
            eng.on_label(labels[li])
            li += 1
        f = eng.on_transaction(t)
        out.append(tuple(f[i] for i in T2_COLS))
    return out


def _serve(
    txns: list[TxnIn],
    labels: list[LabelIn],
    *,
    lead_ms: int = 0,
    retention_ms: int | None = None,
    batch: int = 50,
    agg: t2.T2Aggregator | None = None,
) -> tuple[list[t2.T2Read], dict[str, bytes]]:
    """Micro-batched serving; the aggregator's watermark is the batch's need + ``lead_ms``."""
    agg = agg or t2.T2Aggregator(retention_ms=retention_ms)
    events = _merged(txns, labels)
    store: dict[str, bytes] = {}
    wm: int | None = None
    ei = 0
    reads = []
    for i in range(0, len(txns), batch):
        chunk = txns[i : i + batch]
        target = max(t2_snapshot(t.ts) for t in chunk) - 1 + lead_ms
        while ei < len(events) and events[ei].ts <= target:
            agg.add(events[ei])
            ei += 1
        writes, new_wm = agg.advance(target)
        store.update(writes)
        wm = new_wm if new_wm is not None else wm
        for t in chunk:
            raws = [store.get(k) if k else None for k in t2.entity_keys(t)]
            reads.append(t2.assemble(t, wm, raws))
    return reads, store


def test_snapshots_match_reference_exactly(stream: tuple[list[TxnIn], list[LabelIn]]) -> None:
    txns, labels = stream
    ref = _reference_t2(txns, labels)
    reads, _ = _serve(txns, labels)
    assert all(r.exact for r in reads)
    got = [t2_features(r.values) for r in reads]
    mismatches = [(i, ref[i], got[i]) for i in range(len(txns)) if ref[i] != got[i]]
    assert not mismatches, mismatches[:3]
    assert any(r.values.device_cards > 1 for r in reads)  # shared devices exercised
    assert any(r.values.m_cb_30d for r in reads)  # labels exercised


def test_aggregator_far_ahead_is_exact_with_unbounded_retention(
    stream: tuple[list[TxnIn], list[LabelIn]],
) -> None:
    txns, labels = stream
    ref = _reference_t2(txns, labels)
    reads, _ = _serve(txns, labels, lead_ms=10 * 86_400_000)
    assert [t2_features(r.values) for r in reads] == ref


def test_overrun_is_flagged_when_versions_were_pruned(
    stream: tuple[list[TxnIn], list[LabelIn]],
) -> None:
    txns, labels = stream
    reads, _ = _serve(txns, labels, lead_ms=86_400_000, retention_ms=60_000)
    assert any(r.overrun for r in reads)
    assert all(not r.exact for r in reads if r.overrun)


def test_lagging_aggregator_is_flagged_stale(stream: tuple[list[TxnIn], list[LabelIn]]) -> None:
    txns, labels = stream
    ref = _reference_t2(txns, labels)
    reads, _ = _serve(txns, labels, lead_ms=-60_000, batch=1)
    assert all(not r.exact and r.stale_ms >= 60_000 for r in reads)
    # stale reads are the newest available, never newer than needed
    got = [t2_features(r.values) for r in reads]
    assert sum(g == f for g, f in zip(got, ref, strict=True)) > len(ref) // 2


def test_checkpoint_restart_rewrites_identical_versions(
    stream: tuple[list[TxnIn], list[LabelIn]],
) -> None:
    txns, labels = stream
    events = _merged(txns, labels)
    mid = len(events) // 2
    agg = t2.T2Aggregator(retention_ms=None)
    for e in events[:mid]:
        agg.add(e)
    agg.advance(events[mid].ts - 1)
    checkpoint = pickle.dumps(agg)

    def finish(a: t2.T2Aggregator) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        for e in events[mid:]:
            a.add(e)
        w, _ = a.advance(events[-1].ts + 3 * PARAMS.t2_period_ms)
        out.update(w)
        return out

    first = finish(agg)
    second = finish(pickle.loads(checkpoint))  # noqa: S301 - crash after the checkpoint, replay
    assert first == second


def test_late_events_are_counted_and_applied_to_the_next_snapshot() -> None:
    base = 1_767_571_200_000
    mk = lambda i, ts, card: TxnIn(  # noqa: E731
        f"{i:036d}", ts, card, "M1", 5411, 1000, True, 0.0, 0.0, "US", "US", "D1", None
    )
    agg = t2.T2Aggregator()
    agg.add(mk(1, base + 1_000, "C1"))
    _, wm = agg.advance(base + 20_000)
    assert wm == base + 20_000  # (20_000 + 1) // period * period
    agg.add(mk(2, base + 2_000, "C2"))  # older than the published watermark
    assert agg.late_events == 1
    writes, _ = agg.advance(base + 30_000)
    dev = t2.Versions.decode(writes[next(k for k in writes if ":t2:d:D1" in k)])
    assert dev.items[-1][1] == (2,)


def test_versions_round_trip_and_random_reads() -> None:
    v = t2.Versions(100, [(100, (1,)), (200, (2,)), (300, (0,))])
    assert t2.Versions.decode(v.encode()) == v
    rng = random.Random(0)
    for _ in range(100):
        need = rng.randrange(0, 400)
        value, overrun = t2._pick(v.encode(), need)
        assert not overrun
        expected = None if need < 100 else (1,) if need < 200 else (2,) if need < 300 else (0,)
        assert value == expected
