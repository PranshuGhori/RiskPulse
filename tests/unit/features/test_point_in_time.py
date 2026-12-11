"""Point-in-time correctness, label leakage and replay safety of the reference engine.

These are the properties that make the backfill a faithful training set (ADR-0009):

1. **No future dependence.** A transaction's features depend only on events strictly before
   it in canonical order. Perturbing or deleting anything later changes nothing.
2. **T2 snapshots.** Cross-entity features see only events before the snapshot boundary
   ``B(t)`` (at least ``t2_lag`` old, on a ``t2_period`` grid), exactly as the online
   aggregator publishes them (ADR-0016).
3. **Label leakage.** A label affects only features of transactions whose snapshot boundary
   lies after its ``label_ts``. Nothing about the labelled transaction itself changes.
4. **Replay safety.** A redelivered ``txn_id`` returns the original features and does not
   alter state.
"""

from __future__ import annotations

import dataclasses
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from riskpulse.features.engine import BucketWindow, FeatureEngine, LabelIn, TxnIn
from riskpulse.features.spec import (
    DEFAULTS,
    FEATURE_INDEX,
    FEATURE_NAMES,
    FEATURES,
    N_FEATURES,
    PARAMS,
    Tier,
    names_for,
    t2_snapshot,
)

T0_MS = 1_767_571_200_000  # 2026-01-05 00:00 UTC
LAG = PARAMS.t2_lag_ms
PERIOD = PARAMS.t2_period_ms


def _txn(i: int, ts: int, card: str, merchant: str = "M1", **kw: object) -> TxnIn:
    base: dict[str, object] = {
        "txn_id": f"{i:036d}",
        "ts": ts,
        "card": card,
        "merchant": merchant,
        "mcc": 5411,
        "amount_cents": 2500,
        "ecom": True,
        "lat": 40.7,
        "lon": -74.0,
        "issuer_country": "US",
        "merchant_country": "US",
        "device": "D1",
        "ip": "IP1",
    }
    base.update(kw)
    return TxnIn(**base)  # type: ignore[arg-type]


def _random_stream(rng: random.Random, n: int) -> list[TxnIn]:
    ts = T0_MS
    out = []
    for i in range(n):
        ts += rng.choice([0, 500, 4_000, 30_000, 400_000, 7_200_000])
        out.append(
            _txn(
                i,
                ts,
                card=f"C{rng.randrange(6)}",
                merchant=f"M{rng.randrange(4)}",
                amount_cents=rng.choice([99, 450, 2500, 12_000, 90_000]),
                ecom=rng.random() < 0.6,
                lat=rng.uniform(25, 48),
                lon=rng.uniform(-120, -70),
                merchant_country=rng.choice(["US", "US", "GB"]),
                device=f"D{rng.randrange(5)}",
                ip=f"IP{rng.randrange(5)}",
            )
        )
    return out


def _run(stream: list[TxnIn], labels: list[LabelIn] = ()) -> list[tuple[float, ...]]:  # type: ignore[assignment]
    eng = FeatureEngine()
    ls = sorted(labels, key=lambda lab: (lab.ts, lab.txn_id))
    j = 0
    out = []
    for t in stream:
        while j < len(ls) and ls[j].ts <= t.ts:
            eng.on_label(ls[j])
            j += 1
        out.append(eng.on_transaction(t))
    return out


# --------------------------------------------------------------------------- spec
def test_spec_layout() -> None:
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == N_FEATURES == len(DEFAULTS)
    assert names_for(Tier.T0, Tier.T1, Tier.T2) == FEATURE_NAMES
    # tiers are contiguous, in order: models can slice by tier
    tiers = [f.tier for f in FEATURES]
    assert tiers == sorted(tiers, key=lambda t: list(Tier).index(t))


def test_first_transaction_produces_defaults_for_history_features() -> None:
    f = FeatureEngine().on_transaction(_txn(0, T0_MS, "C1"))
    assert len(f) == N_FEATURES
    for feat, value in zip(FEATURES, f, strict=True):
        if feat.tier is not Tier.T0 and feat.name != "is_new_device":
            assert value == pytest.approx(feat.default), feat.name


# --------------------------------------------------------------------------- 1. no future
@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), cut=st.integers(1, 59))
def test_features_do_not_depend_on_the_future(seed: int, cut: int) -> None:
    rng = random.Random(seed)
    stream = _random_stream(rng, 60)
    base = _run(stream)

    # Replace everything after `cut` with unrelated traffic on the same entities.
    future = [
        dataclasses.replace(t, amount_cents=rng.randrange(1, 10**6), merchant="MX")
        for t in stream[cut:]
    ]
    rng.shuffle(future)
    future.sort(key=lambda t: t.ts)  # keep order valid, contents changed
    perturbed = _run(stream[:cut] + future)
    assert perturbed[:cut] == base[:cut]
    assert _run(stream[:cut]) == base[:cut]  # truncation, the extreme perturbation


def test_t1_sees_previous_same_millisecond_event_in_stream_order() -> None:
    a = _txn(1, T0_MS, "C1")
    b = _txn(2, T0_MS, "C1")
    fa, fb = _run([a, b])
    i = FEATURE_INDEX["card_count_10m"]
    assert fa[i] == 0
    assert fb[i] == 1  # strictly prior in canonical (event_ts, txn_id) order


# --------------------------------------------------------------------------- 2. snapshots
def test_t2_snapshot_grid() -> None:
    assert T0_MS % PERIOD == 0
    assert t2_snapshot(T0_MS + LAG + PERIOD - 1) == T0_MS
    assert t2_snapshot(T0_MS + LAG + PERIOD) == T0_MS + PERIOD
    for t in range(T0_MS, T0_MS + 4 * PERIOD, 777):  # staleness always in (lag, lag+period]
        assert LAG < t - (t2_snapshot(t) - 1) <= LAG + PERIOD


def test_t2_features_read_lagged_snapshots() -> None:
    i_dev = FEATURE_INDEX["device_cards_24h"]
    i_7d = FEATURE_INDEX["card_log_count_7d"]
    # An event at T0 is in snapshot T0 + PERIOD, read from t >= T0 + PERIOD + LAG.
    visible_from = T0_MS + PERIOD + LAG
    f = _run(
        [
            _txn(1, T0_MS, "C1", device="DX"),
            _txn(2, visible_from - 1, "C2", device="DX"),
            _txn(3, visible_from, "C3", device="DX"),
        ]
    )
    assert f[1][i_dev] == 0  # snapshot T0 does not contain the event at T0
    assert f[2][i_dev] == 1
    # An event exactly on a boundary belongs to the *next* snapshot.
    g = _run(
        [
            _txn(1, T0_MS + PERIOD, "C1", device="DY"),
            _txn(2, visible_from, "C2", device="DY"),
            _txn(3, visible_from + PERIOD, "C3", device="DY"),
        ]
    )
    assert g[1][i_dev] == 0
    assert g[2][i_dev] == 1
    # T1 is synchronous, the T2 card window is lagged
    h = _run([_txn(1, T0_MS, "C1"), _txn(2, T0_MS + 1000, "C1")])
    assert h[1][FEATURE_INDEX["card_count_10m"]] == 1
    assert h[1][i_7d] == 0


def test_device_distinct_cards_expire_after_window() -> None:
    i = FEATURE_INDEX["device_cards_24h"]
    day = 86_400_000
    # C1 at T0 leaves the 24 h window once the anchor r = B(t) - 1 reaches T0 + 24 h.
    gone_from = T0_MS + day + PERIOD + LAG
    f = _run(
        [
            _txn(1, T0_MS, "C1", device="DX"),
            _txn(2, gone_from - 1, "C2", device="DX"),
            _txn(3, gone_from, "C3", device="DX"),
        ]
    )
    assert f[1][i] == 1
    assert f[2][i] == 0  # C1 expired; C2 is not yet in a readable snapshot


# --------------------------------------------------------------------------- 3. labels
def test_labels_affect_only_transactions_whose_snapshot_follows_label_ts() -> None:
    rng = random.Random(3)
    stream = _random_stream(rng, 300)
    labelled = stream[40]
    label_ts = labelled.ts + 3 * 3_600_000
    label = LabelIn(labelled.txn_id, label_ts, labelled.card, labelled.merchant)
    without = _run(stream)
    with_label = _run(stream, [label])
    i = FEATURE_INDEX["merchant_cb_rate_30d"]
    changed = [k for k in range(len(stream)) if without[k] != with_label[k]]
    assert changed, "label should become visible eventually"
    for k in changed:
        assert t2_snapshot(stream[k].ts) > label_ts
        assert stream[k].ts >= label_ts + LAG
        diff = [n for n in range(N_FEATURES) if without[k][n] != with_label[k][n]]
        assert diff == [i]  # labels feed exactly one feature


def test_chargeback_rate_is_smoothed_towards_prior() -> None:
    i = FEATURE_INDEX["merchant_cb_rate_30d"]
    stream = [_txn(k, T0_MS + k * 60_000, f"C{k}", merchant="MZ") for k in range(50)]
    labels = [LabelIn(stream[0].txn_id, T0_MS + 1, "C0", "MZ")]
    f = _run(stream, labels)
    assert f[0][i] == pytest.approx(PARAMS.chargeback_prior_rate)
    late = f[-1][i]
    assert PARAMS.chargeback_prior_rate < late < 1 / 40  # shrunk well below the raw ratio


# --------------------------------------------------------------------------- 4. replay
def test_duplicate_delivery_returns_first_features_and_leaves_state() -> None:
    rng = random.Random(9)
    stream = _random_stream(rng, 80)
    clean = _run(stream)
    eng = FeatureEngine()
    replayed = []
    for k, t in enumerate(stream):
        replayed.append(eng.on_transaction(t))
        if k % 7 == 3:  # redeliver an earlier event, as after a consumer crash
            j = rng.randrange(max(0, k - 5), k + 1)
            dup = dataclasses.replace(stream[j], ts=t.ts)  # arrives later
            assert eng.on_transaction(dup) == clean[j]
    assert replayed == clean
    assert eng.duplicates == len(range(3, 80, 7))


def test_dedupe_window_expires() -> None:
    eng = FeatureEngine(dedupe_ttl_ms=1000)
    a = _txn(1, T0_MS, "C1")
    first = eng.on_transaction(a)
    assert eng.on_transaction(dataclasses.replace(a, ts=T0_MS + 1000)) == first
    eng.on_transaction(_txn(2, T0_MS + 5000, "C2"))
    eng.on_transaction(dataclasses.replace(a, ts=T0_MS + 5000))
    assert eng.duplicates == 1  # past TTL it is a new event (documented limit, ADR-0006)


# --------------------------------------------------------------------------- windows
@settings(max_examples=60, deadline=None)
@given(
    events=st.lists(st.integers(0, 50 * 60_000), min_size=0, max_size=40),
    q=st.integers(0, 60 * 60_000),
)
def test_bucket_window_matches_brute_force(events: list[int], q: int) -> None:
    width, k = 60_000, 10
    w = BucketWindow(width, k)
    events = sorted(events)
    seen = [e for e in events if e <= q]
    for e in seen:
        w.add(e, 100, 1)
    cur = q // width
    expected = sum(1 for e in seen if cur - k < e // width <= cur)
    n, amount, small = w.query(q)
    assert (n, amount, small) == (expected, 100 * expected, expected)
