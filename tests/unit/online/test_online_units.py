"""Online components that need neither Kafka nor Redis (those are integration-tested)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import orjson
import pytest
import redis
from redis.exceptions import NoScriptError

from riskpulse.features.engine import T1Snapshot, T2Values, TxnIn
from riskpulse.features.spec import FEATURE_SPEC_VERSION, N_FEATURES
from riskpulse.infra.topics import TXN_LABELS, TXN_RAW, TXN_SCORED
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.scorer import Scorer
from riskpulse.online import keys, t1
from riskpulse.online.aggregator import PartitionClock
from riskpulse.online.events import decode_label, decode_txn, epoch_ms
from riskpulse.online.persist import rows_for
from riskpulse.online.scoring import DECISIONS, CircuitBreaker, Models, ScoringCore
from riskpulse.online.store import OnlineFeatures
from riskpulse.online.t2 import T2Read
from riskpulse.schemas.events import Decision, ScoredTransaction
from tests.helpers import SimRun, tiny_config


@pytest.fixture(scope="module")
def raw_events() -> list[tuple[bytes, bytes]]:
    from riskpulse.simulator.sinks.kafka import _label_records, _txn_records

    run = SimRun(tiny_config(days=2))
    txns = [(k, v) for _, k, v in _txn_records(run.transactions.slice(0, 50))]
    labs = [(k, v) for _, k, v in _label_records(run.labels)]
    return txns + labs


# ---------------------------------------------------------------- events
def test_decode_round_trip_and_exact_milliseconds(raw_events: list[tuple[bytes, bytes]]) -> None:
    txns = [v for _, v in raw_events if b'"transaction"' in v]
    x, ev = decode_txn(txns[0])
    assert x.ts == epoch_ms(ev.event_ts)
    assert x.ts % 1000 == int(orjson.loads(txns[0])["event_ts"][20:23])
    labels = [v for _, v in raw_events if b'"label"' in v]
    if labels:
        lab = decode_label(labels[0])
        assert lab.merchant is not None


# ---------------------------------------------------------------- T1 client helpers
def test_script_is_rendered_from_the_spec() -> None:
    src = t1.render_script()
    assert "{{" not in src.replace("{{NEWEST}", "")
    assert "60000" in src
    assert "cmsgpack" in src


def test_script_args_send_exact_floats() -> None:
    t = TxnIn("x" * 36, 1_767_571_200_123, "C1", "M1", 5411, 1234, True, 40.1, -74.2, "US", "GB",
              None, "1.2.3.4")  # fmt: skip
    a = t1.script_args(t)
    assert float(a[2]) == math.log1p(12.34)
    assert a[9] == ""
    assert a[10] == "1"
    assert t1.script_keys(t)[0] == keys.card_state("C1")


def test_parse_reply_round_trip_and_rejects_garbage() -> None:
    snap = T1Snapshot(3, 1, 2, 1.5, -2.5, 3.0, -4.0, 0.1, 0.2, 0.3, 0.4,
                      1, 0, 2, 300, 3, 400, 2, 1, True, False, True)  # fmt: skip
    reply = [b"dup", *[(repr(v) if isinstance(v, float) else str(int(v))).encode() for v in snap]]
    got, dup, memo = t1.parse_reply(reply)
    assert dup
    assert got == snap
    assert memo is None
    assert t1.parse_reply([*reply, b""])[2] is None  # duplicate whose decision was not stored
    assert t1.parse_reply([*reply, b"\x01abc"])[2] == b"\x01abc"
    with pytest.raises(ValueError, match="unexpected T1 reply"):
        t1.parse_reply([b"new", b"1"])


def test_decision_memo_round_trips_exactly() -> None:
    from riskpulse.online.memo import T2_COLUMNS, Memo

    t2 = tuple(float(np.float32(v)) for v in (3.0, 0.1, 2.302585, 0.0021, 4.2, 7.7))
    assert len(t2) == len(T2_COLUMNS)
    memo = Memo(0.123456789012345, 2, 1234, None, t2, "2026-12-12T17:15:48.123Z", "094039e81676")
    raw = memo.encode()
    assert len(raw) < 100  # ADR-0031 sizing: the memo's value stays under 100 bytes
    assert Memo.decode(raw) == memo
    assert Memo.decode(Memo(0.5, 0, 1, 0, t2, "x", "m").encode()).t2_stale_ms == 0
    huge = Memo(0.5, 0, 10**13, None, t2, "x", "m")  # a batch "started" days ago: no overflow
    assert Memo.decode(huge.encode()).latency_us == 10**13
    with pytest.raises(ValueError, match="version"):
        Memo.decode(b"\x09" + raw[1:])
    with pytest.raises(ValueError, match="trailing"):
        Memo.decode(raw + b"x")


def test_keys_share_a_card_hash_tag() -> None:
    assert "{c:C9}" in keys.card_state("C9")
    assert "{c:C9}" in keys.seen("C9", "t")
    assert "{c:C9}" in keys.decision("C9", "t")
    assert keys.t2_entity(keys.CARD7, "C9").endswith("{c:C9}")
    assert keys.t2_watermark().startswith(f"rp:{FEATURE_SPEC_VERSION}:")


# ---------------------------------------------------------------- aggregator clock
def test_partition_clock_watermark() -> None:
    now = [0.0]
    c = PartitionClock(allowed_lateness_ms=1_000, idle_grace_s=0.05, clock=lambda: now[0])
    parts = [("a", 0), ("a", 1)]
    assert c.watermark(parts) is None
    c.observe(("a", 0), 10_000)
    assert c.watermark(parts) is None  # partition 1 has no timestamp and is not known idle
    c.observe(("a", 1), 7_000)
    assert c.watermark(parts) == 7_000  # the slowest active partition bounds it
    c.caught_up[("a", 1)] = True
    assert c.watermark(parts) == 7_000  # idle, but 10_000 was seen less than the grace ago
    now[0] = 0.06
    assert c.watermark(parts) == 9_000  # settled: newest - lateness
    c.observe(("a", 0), 20_000)  # newer data arrives; idle bound stays on the settled value
    assert c.watermark(parts) == 9_000
    now[0] = 0.2
    assert c.watermark(parts) == 19_000


# ---------------------------------------------------------------- scoring core
class _Const:
    def __init__(self, features: tuple[str, ...]) -> None:
        self.features = features

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X[:, 0] / 10.0, 0.01, 0.99)


def _models() -> Models:
    cal = Calibrator("none")
    thr = {"0.001": 0.5, "0.01": 0.3}
    return Models(Scorer(_Const(("log_amount",)), cal, thr), "champ",
                  Scorer(_Const(("log_amount",)), cal, thr), "deg")  # fmt: skip


class _Store:
    """Row ``i`` has every feature equal to ``i``; row 1 is a redelivery without a memo."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0
        self.memos: dict[str, Any] = {}  # txn_id -> Memo, as stored by remember()
        self.fail_remember = False

    def compute(self, txns: list[TxnIn]) -> list[OnlineFeatures]:
        self.calls += 1
        if self.fail:
            raise redis.ConnectionError("down")
        read = T2Read(T2Values(0, 0, None, None, None, 0, 0), True, 0, False)
        return [
            OnlineFeatures(
                (float(i),) * N_FEATURES, i == 1 or t.txn_id in self.memos, read,
                self.memos.get(t.txn_id),
            )
            for i, t in enumerate(txns)
        ]  # fmt: skip

    def remember(self, txns: list[TxnIn], memos: list[Any]) -> None:
        if self.fail_remember:
            raise redis.ConnectionError("down")
        for t, memo in zip(txns, memos, strict=True):
            self.memos.setdefault(t.txn_id, memo)  # NX


def _batch(raw_events: list[tuple[bytes, bytes]]) -> tuple[list[TxnIn], list[Any]]:
    decoded = [decode_txn(v) for _, v in raw_events if b'"transaction"' in v][:3]
    return [d[0] for d in decoded], [d[1] for d in decoded]


def test_decide_thresholds() -> None:
    sc = Scorer(model=None, calibrator=Calibrator("none"), thresholds={"0.001": 0.5, "0.01": 0.3})
    codes = sc.decide(np.array([0.6, 0.4, 0.1]))
    assert [DECISIONS[int(c)] for c in codes] == [
        Decision.DECLINE, Decision.REVIEW, Decision.APPROVE,
    ]  # fmt: skip


def test_escalation_rules_apply_online_but_never_in_degraded_mode(
    raw_events: list[tuple[bytes, bytes]],
) -> None:
    from riskpulse.ml.decision import DecisionPolicy, EscalationRule
    from riskpulse.online import metrics as om

    txns, evs = _batch(raw_events)
    rule = EscalationRule("test_rule", "log_speed_kmh", 1.5)  # fires on row 2 (features = 2.0)
    models = _models()
    models.champion.policy = DecisionPolicy(0.5, 0.3, (rule,))
    models.degraded.policy = DecisionPolicy(0.5, 0.3, (rule,))
    counter = om.SCORER_RULE_ESCALATIONS.labels("test_rule")
    before = counter._value.get()
    out = ScoringCore(_Store(), models, CircuitBreaker()).score(txns, evs, 0.0)  # type: ignore[arg-type]
    decisions = [ScoredTransaction.model_validate_json(b).decision for _, b in out.payloads]
    assert decisions == [Decision.APPROVE, Decision.APPROVE, Decision.REVIEW]  # score 0.2: rule
    assert counter._value.get() == before + 1
    deg = ScoringCore(None, models, CircuitBreaker()).score(txns, evs, 0.0)
    assert deg.degraded
    assert counter._value.get() == before + 1  # no rules without T1 features


def test_scoring_core_payloads_satisfy_the_contract(raw_events: list[tuple[bytes, bytes]]) -> None:
    txns, evs = _batch(raw_events)
    core = ScoringCore(_Store(), _models(), CircuitBreaker())  # type: ignore[arg-type]
    out = core.score(txns, evs, started=0.0)
    assert not out.degraded
    parsed = [ScoredTransaction.model_validate_json(b) for _, b in out.payloads]
    assert [p.txn_id for p in parsed] == [t.txn_id for t in txns]
    assert parsed[1].replayed
    assert not parsed[0].replayed
    assert parsed[0].t2_stale_ms == 0
    assert len(parsed[0].features) == N_FEATURES


class _Always:
    def __init__(self, features: tuple[str, ...]) -> None:
        self.features = features

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), 0.99)


def test_redelivery_re_emits_the_first_decision_even_after_a_model_change(
    raw_events: list[tuple[bytes, bytes]],
) -> None:
    """ADR-0032: a redelivered transaction's record equals its first record but for
    ``replayed``, although T2 and the champion have both changed since."""
    from riskpulse.online import metrics as om

    txns, evs = _batch(raw_events)
    store = _Store()
    core = ScoringCore(store, _models(), CircuitBreaker())  # type: ignore[arg-type]
    first = [orjson.loads(b) for _, b in core.score(txns, evs, started=0.0).payloads]
    assert set(store.memos) == {t.txn_id for t in txns}  # every fresh decision remembered
    assert store.memos[txns[1].txn_id].scored_at == first[1]["scored_at"]

    models = _models()  # a new champion that declines everything
    models.champion = Scorer(
        _Always(("log_amount",)), Calibrator("none"), models.champion.thresholds
    )
    models.champion_id = "champ-2"
    core.models = models
    memo_hits = om.SCORER_REPLAYS.labels("memo")
    before = memo_hits._value.get()
    again = [
        orjson.loads(b) for _, b in core.score(txns, evs, started=time.perf_counter()).payloads
    ]
    assert memo_hits._value.get() == before + len(txns)
    for a, b in zip(first, again, strict=True):
        assert b["replayed"]
        assert {**b, "replayed": a["replayed"]} == a  # identical, bit for bit
    assert {b["model_version"] for b in again} == {"champ"}
    assert any(b["decision"] != Decision.DECLINE.value for b in again)


def test_a_failed_memo_write_still_emits_the_records_and_opens_the_breaker(
    raw_events: list[tuple[bytes, bytes]],
) -> None:
    txns, evs = _batch(raw_events)
    store = _Store()
    store.fail_remember = True
    breaker = CircuitBreaker()
    out = ScoringCore(store, _models(), breaker).score(txns, evs, started=0.0)  # type: ignore[arg-type]
    assert len(out.payloads) == len(txns)
    assert not out.degraded  # the features were read; only the memo write failed
    assert not breaker.allow()


def test_redis_failure_opens_breaker_and_scores_degraded(
    raw_events: list[tuple[bytes, bytes]],
) -> None:
    txns, evs = _batch(raw_events)
    now = [0.0]
    breaker = CircuitBreaker(cooldown_s=5, clock=lambda: now[0])
    store = _Store(fail=True)
    core = ScoringCore(store, _models(), breaker)  # type: ignore[arg-type]
    first = core.score(txns, evs, started=0.0)
    assert first.degraded
    assert store.calls == 1
    core.score(txns, evs, started=0.0)
    assert store.calls == 1  # breaker open: Redis not even tried
    now[0] = 6.0
    store.fail = False
    third = core.score(txns, evs, started=0.0)
    assert store.calls == 2  # half-open trial succeeded
    assert not third.degraded
    body = ScoredTransaction.model_validate_json(first.payloads[0][1])
    assert body.degraded
    assert body.model_version == "deg"
    assert body.t2_stale_ms is None


# ---------------------------------------------------------------- persistence mapping
def test_rows_for_each_topic(raw_events: list[tuple[bytes, bytes]]) -> None:
    txn = next(v for _, v in raw_events if b'"transaction"' in v)
    rows = rows_for(TXN_RAW.name, txn)
    assert [t for t, _ in rows] == ["transactions_by_card", "transactions_by_day"]
    assert 0 <= rows[1][1][1] < 16
    txns, evs = _batch(raw_events)
    scored = ScoringCore(_Store(), _models(), CircuitBreaker()).score(txns, evs, 0.0)  # type: ignore[arg-type]
    table, row = rows_for(TXN_SCORED.name, scored.payloads[0][1], partition=3, offset=42)[0]
    assert table == "score_log_by_txn"
    assert row[1:3] == (3, 42)  # keyed by the record's log position (ADR-0032)
    with pytest.raises(ValueError, match="log position"):
        rows_for(TXN_SCORED.name, scored.payloads[0][1])
    labels = [v for _, v in raw_events if b'"label"' in v]
    if labels:
        assert rows_for(TXN_LABELS.name, labels[0])[0][0] == "labels_by_txn"
    with pytest.raises(ValueError, match="unexpected topic"):
        rows_for("other", txn)


# ---------------------------------------------------------------- store (fake Redis)
class _FakePipe:
    def __init__(self, r: _FakeRedis) -> None:
        self.r, self.ops = r, []

    def get(self, k: str) -> None:
        self.ops.append(("get", k))

    def set(self, k: str, v: Any, px: int | None = None, nx: bool = False) -> None:
        self.ops.append(("set", k, v, nx))

    def evalsha(self, sha: str, n: int, *a: Any) -> None:
        self.ops.append(("evalsha", sha))

    def execute(self, raise_on_error: bool = True) -> list[Any]:
        if self.r.lose_scripts and any(o[0] == "evalsha" for o in self.ops):
            self.r.lose_scripts = False
            raise NoScriptError("NOSCRIPT")
        out: list[Any] = []
        for op in self.ops:
            if op[0] == "get":
                out.append(self.r.kv.get(op[1]))
            elif op[0] == "set":
                if op[3] and op[1] in self.r.kv:
                    out.append(None)
                    continue
                self.r.kv[op[1]] = op[2]
                out.append(True)
            else:
                out.append(self.r.reply)
        return out


class _FakeRedis:
    def __init__(self, reply: list[bytes]) -> None:
        self.kv: dict[str, Any] = {}
        self.loads = 0
        self.lose_scripts = False
        self.reply = reply

    def script_load(self, src: str) -> str:
        self.loads += 1
        return f"sha{self.loads}"

    def pipeline(self, transaction: bool = False) -> _FakePipe:
        return _FakePipe(self)

    def set(self, k: str, v: Any) -> None:
        self.kv[k] = str(v).encode()

    def delete(self, k: str) -> None:
        self.kv.pop(k, None)


def test_store_assembles_one_round_trip_and_reloads_a_lost_script() -> None:
    from riskpulse.features.engine import t0_features, t1_features, t2_features
    from riskpulse.online.store import OnlineFeatureStore, publish_t2, reset_watermark
    from riskpulse.online.t2 import T2Aggregator
    from tests.helpers import canonical_events

    txns, _ = canonical_events(SimRun(tiny_config(days=1)))
    txns = txns[:40]
    snap = T1Snapshot(2, 1, 1, 1.5, -2.5, 3.0, -4.0, 0.1, 0.2, 0.3, 0.4,
                      1, 0, 2, 300, 3, 400, 2, 1, True, False, True)  # fmt: skip
    reply = [b"new", *[(repr(v) if isinstance(v, float) else str(int(v))).encode() for v in snap]]
    fake = _FakeRedis(reply)
    spec = "test-spec"

    agg = T2Aggregator(retention_ms=None, spec=spec)
    for t in txns:
        agg.add(t)
    writes, wm = agg.advance(txns[-1].ts + 3_600_000)
    publish_t2(fake, writes, wm, spec, chunk=7)  # type: ignore[arg-type]
    assert fake.kv[keys.t2_watermark(spec)] == str(wm).encode()

    store = OnlineFeatureStore(fake, spec=spec)  # type: ignore[arg-type]
    fake.lose_scripts = True
    out = store.compute(txns)
    assert fake.loads == 2  # NoScript → reloaded once, then the batch succeeded
    assert store.compute([]) == []
    for t, o in zip(txns, out, strict=True):
        assert not o.duplicate
        assert o.features == (*t0_features(t), *t1_features(t, snap), *t2_features(o.t2.values))

    reset_watermark(fake, None, spec)  # type: ignore[arg-type]
    assert keys.t2_watermark(spec) not in fake.kv
    reset_watermark(fake, 42, spec)  # type: ignore[arg-type]
    assert fake.kv[keys.t2_watermark(spec)] == b"42"


def test_drift_monitor_sees_champion_rows_only(raw_events: list[tuple[bytes, bytes]]) -> None:
    from riskpulse.monitoring.drift import build_profile
    from riskpulse.online.scoring import DriftMonitor

    txns, evs = _batch(raw_events)
    X = np.random.default_rng(0).normal(size=(500, N_FEATURES)).astype(np.float32)
    mon = DriftMonitor(build_profile(X, window="v", feature_spec_version="x"), window=100)
    ScoringCore(_Store(), _models(), CircuitBreaker(), mon).score(txns, evs, 0.0)  # type: ignore[arg-type]
    ScoringCore(None, _models(), CircuitBreaker(), mon).score(txns, evs, 0.0)  # degraded
    assert mon.window.filled == 0  # nothing is applied on the scoring path
    assert mon.flush(force=True)
    assert mon.window.filled == len(txns)  # degraded rows (T0 defaults) were not kept


def test_dedupe_window_reaches_the_lua_arguments_and_defaults_to_adr_0006() -> None:
    """ADR-0031: the de-dup snapshot TTL is configurable; the default stays 24 h."""
    from riskpulse.config.settings import Settings
    from riskpulse.features.engine import TxnIn
    from riskpulse.online import t1

    t = TxnIn(txn_id="t", ts=1_700_000_000_000, card="c", merchant="m", mcc=5411,
              amount_cents=1234, ecom=False, lat=1.0, lon=2.0, issuer_country="US",
              merchant_country="US", device=None, ip=None)  # fmt: skip
    assert t1.script_args(t)[-2] == t1.SEEN_TTL_MS == 86_400_000
    assert t1.script_args(t, 300_000)[-2] == 300_000
    assert t1.script_args(t, 300_000)[-1] == t1.STATE_TTL_MS  # card state TTL unchanged
    assert Settings().redis.dedupe_window_s == 86_400.0
