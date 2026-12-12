"""Online/offline feature parity and replay safety against a live Redis (ADR-0006, ADR-0016).

The online path (T1 Lua script + T2 snapshot aggregator, read through one pipelined round
trip) must reproduce every feature of the reference engine **bit for bit** for every
transaction whose T2 snapshot was published in time. Duplicate deliveries must return the
first delivery's features and leave state untouched.

Only Redis is needed. Each test uses its own key namespace (a fake spec version) and
deletes it afterwards.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Iterator

import pytest
import redis
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from riskpulse.config.settings import Settings
from riskpulse.features.engine import LabelIn, TxnIn
from riskpulse.features.spec import FEATURE_NAMES, t2_snapshot
from riskpulse.online import keys
from riskpulse.online.store import OnlineFeatures, OnlineFeatureStore, publish_t2
from riskpulse.online.t2 import T2Aggregator
from tests.helpers import SimRun, canonical_events, reference_features, tiny_config


@pytest.fixture(scope="module")
def client() -> Iterator[redis.Redis]:
    r = redis.Redis.from_url(Settings().redis.url)
    r.ping()
    yield r
    r.close()


@pytest.fixture(scope="module")
def stream() -> tuple[list[TxnIn], list[LabelIn]]:
    return canonical_events(SimRun(tiny_config(days=6)))


@pytest.fixture(scope="module")
def reference(stream: tuple[list[TxnIn], list[LabelIn]]) -> list[tuple[float, ...]]:
    return reference_features(*stream)


def _namespace(client: redis.Redis) -> Iterator[str]:
    spec = f"test-{uuid.uuid4().hex[:12]}"
    yield spec
    for k in client.scan_iter(match=f"{keys.prefix(spec)}*", count=5_000):
        client.delete(k)


@pytest.fixture
def spec(client: redis.Redis) -> Iterator[str]:
    yield from _namespace(client)


def _serve(
    client: redis.Redis,
    spec: str,
    txns: list[TxnIn],
    labels: list[LabelIn],
    *,
    batch: int = 64,
    deliveries: list[int] | None = None,
) -> list[OnlineFeatures]:
    """Score ``deliveries`` (indices into txns; default: each once, in order)."""
    store = OnlineFeatureStore(client, spec=spec)
    agg = T2Aggregator(retention_ms=None, spec=spec)
    events = sorted([*txns, *labels], key=lambda e: e.ts)
    order = deliveries if deliveries is not None else list(range(len(txns)))
    ei = 0
    out: list[OnlineFeatures] = []
    for i in range(0, len(order), batch):
        chunk = [txns[j] for j in order[i : i + batch]]
        target = max(t2_snapshot(t.ts) for t in chunk) - 1
        while ei < len(events) and events[ei].ts <= target:
            agg.add(events[ei])
            ei += 1
        writes, wm = agg.advance(target)
        publish_t2(client, writes, wm, spec)
        out.extend(store.compute(chunk))
    return out


def _first_mismatch(
    ref: list[tuple[float, ...]], got: list[tuple[float, ...]]
) -> tuple[int, str, float, float] | None:
    for i, (a, b) in enumerate(zip(ref, got, strict=True)):
        if a != b:
            j = next(k for k in range(len(a)) if a[k] != b[k])
            return i, FEATURE_NAMES[j], a[j], b[j]
    return None


def test_online_features_equal_reference_bit_for_bit(
    client: redis.Redis,
    spec: str,
    stream: tuple[list[TxnIn], list[LabelIn]],
    reference: list[tuple[float, ...]],
) -> None:
    txns, labels = stream
    got = _serve(client, spec, txns, labels)
    assert all(g.t2.exact for g in got)
    assert not any(g.duplicate for g in got)
    assert _first_mismatch(reference, [g.features for g in got]) is None


def test_script_survives_a_flushed_script_cache(
    client: redis.Redis, spec: str, stream: tuple[list[TxnIn], list[LabelIn]]
) -> None:
    txns, _ = stream
    store = OnlineFeatureStore(client, spec=spec)
    store.compute(txns[:3])
    client.script_flush()
    assert len(store.compute(txns[3:6])) == 3


@settings(
    max_examples=8,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
@given(seed=st.integers(0, 2**31), dup_rate=st.floats(0.02, 0.3))
def test_duplicate_deliveries_return_first_features_and_never_double_count(
    client: redis.Redis,
    stream: tuple[list[TxnIn], list[LabelIn]],
    reference: list[tuple[float, ...]],
    seed: int,
    dup_rate: float,
) -> None:
    """ADR-0006 property: any pattern of redelivery (as after crashes or rebalances) gives
    the same per-event features and the same final state as clean delivery."""
    txns, labels = stream
    n = 2_500  # a prefix keeps each example fast
    rng = random.Random(seed)
    deliveries: list[int] = []
    for i in range(n):
        deliveries.append(i)
        if rng.random() < dup_rate:  # redeliver a recent event, possibly several times
            deliveries.extend(
                rng.randrange(max(0, i - 200), i + 1) for _ in range(rng.randint(1, 3))
            )
    for spec in _namespace(client):
        got = _serve(client, spec, txns[:n], labels, deliveries=deliveries)
        first: dict[int, tuple[float, ...]] = {}
        for idx, g in zip(deliveries, got, strict=True):
            if idx in first:
                assert g.duplicate
                assert g.features == first[idx]  # replay returns the stored answer
            else:
                assert not g.duplicate
                first[idx] = g.features
        assert _first_mismatch(reference[:n], [first[i] for i in range(n)]) is None
