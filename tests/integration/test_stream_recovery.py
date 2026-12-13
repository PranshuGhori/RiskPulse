"""Scoring worker against live Kafka + Redis: crash recovery, DLQ, degraded mode (ADR-0017).

The crash test is deterministic: the worker is made to fail *after* its Redis writes and
before its offset commit, which is the window a real crash or rebalance exposes. A new
worker in the same group then receives the batch again. The invariants (ADR-0006):

* no transaction is lost;
* a re-delivered transaction re-emits its first record: same score, decision, model and
  features (``replayed=true``, ADR-0032);
* card state is never double counted: every transaction's T0+T1 features equal the
  reference engine's.
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pytest
import redis
from confluent_kafka import Consumer, Producer, TopicPartition

from riskpulse.config.settings import Settings
from riskpulse.features.spec import FEATURE_SPEC_VERSION, N_FEATURES, Tier, names_for
from riskpulse.infra.topics import TXN_DLQ, TXN_RAW, TXN_SCORED
from riskpulse.ml import models as zoo
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.registry import Registry, Stage
from riskpulse.ml.scorer import Scorer
from riskpulse.online import keys
from riskpulse.online.kafka_util import end_offsets, start_group_at
from riskpulse.online.scoring import ScoringWorker
from riskpulse.simulator.pacing import UnpacedPacer
from riskpulse.simulator.sinks.kafka import KafkaStreamer, producer_config
from tests.helpers import SimRun, canonical_events, reference_features, tiny_config

N_T01 = len(names_for(Tier.T0, Tier.T1))


def _tiny_scorer(model: Any, rng: np.random.Generator) -> Scorer:
    X = rng.normal(size=(600, N_FEATURES)).astype(np.float32)
    X[:, 7] = rng.integers(5000, 5010, 600)  # mcc
    y = (rng.random(600) < 0.2).astype(np.int8)
    model.fit(X, y)
    s = model.score(X)
    cal = Calibrator("platt").fit(s, y)
    p = cal.predict(s)
    return Scorer(
        model, cal, {"0.001": float(np.quantile(p, 0.99)), "0.01": float(np.quantile(p, 0.9))}
    )


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("registry")
    reg = Registry(root)
    rng = np.random.default_rng(0)
    for scorer, stage in (
        (_tiny_scorer(zoo.logreg(1.0), rng), Stage.CHAMPION),
        (_tiny_scorer(zoo.hgb("hgb_t0", (Tier.T0,), max_iter=10), rng), Stage.DEGRADED),
    ):
        b = reg.register(
            scorer, {"model": stage.value, "feature_spec_version": FEATURE_SPEC_VERSION}
        )
        reg.promote(b.bundle_id, stage)
    return root


@pytest.fixture
def run(settings: Settings) -> Iterator[dict[str, Any]]:
    """Fresh namespace and groups, positioned at the current end of the topics."""
    tag = uuid.uuid4().hex[:8]
    boot = settings.kafka.bootstrap_servers
    ctx = {
        "tag": tag,
        "namespace": f"{FEATURE_SPEC_VERSION}/it-{tag}",
        "group": f"it-scorer-{tag}",
        "start": end_offsets(boot, [TXN_RAW.name, TXN_SCORED.name, TXN_DLQ.name]),
    }
    start_group_at(boot, ctx["group"], [tp for tp in ctx["start"] if tp.topic == TXN_RAW.name])
    yield ctx
    r = redis.Redis.from_url(settings.redis.url)
    for k in r.scan_iter(match=f"{keys.prefix(ctx['namespace'])}*", count=5_000):
        r.delete(k)


def _read(settings: Settings, start: list[TopicPartition], topic: str, expect: int) -> list[Any]:
    c = Consumer(
        {
            "bootstrap.servers": settings.kafka.bootstrap_servers,
            "group.id": f"it-read-{uuid.uuid4().hex[:8]}",
            "enable.auto.commit": False,
        }
    )
    c.assign([tp for tp in start if tp.topic == topic])
    out: list[Any] = []
    deadline = time.time() + 60
    while len(out) < expect and time.time() < deadline:
        out.extend(m for m in c.consume(1000, 0.5) if not m.error())
    c.close()
    return out


def _worker(settings: Settings, registry: Path, run: dict[str, Any], **kw: Any) -> ScoringWorker:
    return ScoringWorker(
        bootstrap=settings.kafka.bootstrap_servers,
        redis_url=kw.pop("redis_url", settings.redis.url),
        registry=registry,
        group=run["group"],
        namespace=run["namespace"],
        idle_exit_s=3.0,
        **kw,
    )


def _produce_tiny(settings: Settings, days: int) -> SimRun:
    cfg = tiny_config(days=days)
    producer = Producer(producer_config(settings.kafka.bootstrap_servers, "it-producer"))
    stats = KafkaStreamer(cfg, producer, UnpacedPacer(), drain_labels=False).run()
    assert stats.failed == 0
    return SimRun(cfg)


def test_crash_between_state_update_and_commit_loses_nothing_and_double_counts_nothing(
    settings: Settings, registry: Path, run: dict[str, Any]
) -> None:
    sim = _produce_tiny(settings, days=2)
    txns, labels = canonical_events(sim)
    ref = {t.txn_id: f for t, f in zip(txns, reference_features(txns, labels), strict=True)}

    crashing = _worker(settings, registry, run, batch_max=200)
    batches = 0
    real_commit = crashing._commit

    def commit_then_crash(msgs: list[Any]) -> None:
        nonlocal batches
        batches += 1
        if batches == 4:  # Redis already updated for this batch; offsets not committed
            raise RuntimeError("simulated crash before commit")
        real_commit(msgs)

    crashing._commit = commit_then_crash  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="simulated crash"):
        crashing.run()
    crashing.consumer.close()

    _worker(settings, registry, run, batch_max=200).run()  # restart: same group, same state

    msgs = _read(settings, run["start"], TXN_SCORED.name, len(txns) + 200)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in msgs:
        body = orjson.loads(m.value())
        by_id[body["txn_id"]].append(body)
    assert set(ref) <= set(by_id), "a transaction was lost"
    redelivered = [v for v in by_id.values() if len(v) > 1]
    assert redelivered, "the crashed batch should have been re-delivered"
    for versions in redelivered:
        # ADR-0032: a redelivery re-emits the first record, all but ``replayed``
        assert all({**v, "replayed": False} == versions[0] for v in versions)
        assert not versions[0]["replayed"]
        assert all(v["replayed"] for v in versions[1:])
    for tid, f in ref.items():
        got = np.asarray(by_id[tid][0]["features"][:N_T01], np.float32)
        assert np.array_equal(got, np.asarray(f[:N_T01], np.float32)), tid


def test_invalid_message_goes_to_dlq_and_the_batch_continues(
    settings: Settings, registry: Path, run: dict[str, Any]
) -> None:
    p = Producer(producer_config(settings.kafka.bootstrap_servers, "it-bad"))
    p.produce(TXN_RAW.name, key=b"C1", value=b'{"event_type": "transaction", "amount_cents": -5}')
    good = SimRun(tiny_config(days=1)).transactions.slice(0, 1).to_pylist()[0]
    good["event_ts"] = good["event_ts"].isoformat().replace("+00:00", "Z")
    p.produce(TXN_RAW.name, key=good["card_id"].encode(), value=orjson.dumps(good))
    assert p.flush(10) == 0
    _worker(settings, registry, run).run()
    dlq = _read(settings, run["start"], TXN_DLQ.name, 1)
    assert len(dlq) == 1
    assert dict(dlq[0].headers())["source_topic"] == TXN_RAW.name.encode()
    assert len(_read(settings, run["start"], TXN_SCORED.name, 1)) == 1


def test_redis_outage_scores_degraded_instead_of_stalling(
    settings: Settings, registry: Path, run: dict[str, Any]
) -> None:
    sim = _produce_tiny(settings, days=1)
    n = sim.transactions.num_rows
    t0 = time.time()
    _worker(settings, registry, run, redis_url="redis://127.0.0.1:1/0", redis_timeout_s=0.05).run()
    bodies = [orjson.loads(m.value()) for m in _read(settings, run["start"], TXN_SCORED.name, n)]
    assert len({b["txn_id"] for b in bodies}) == n
    assert all(b["degraded"] for b in bodies)
    assert time.time() - t0 < 60
