"""Automatic rollback end to end against live Kafka and Redis (ADR-0026 §4-6).

A broken champion is promoted over a sound one. A scoring worker serves it; the bake guard
reads ``txn.scored``, re-scores the same rows with the previous champion, breaches, and rolls
the registry back; the worker follows the pointer without a restart, so traffic produced
after the rollback is scored by the sound model again. This is the CI rollback test that
ADR-0007 asked for.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pytest
from confluent_kafka import Producer

from riskpulse.config.settings import Settings
from riskpulse.features.spec import FEATURE_SPEC_VERSION, Tier
from riskpulse.infra.topics import TXN_RAW, TXN_SCORED
from riskpulse.ml import models as zoo
from riskpulse.ml.registry import Registry, Stage
from riskpulse.online.kafka_util import end_offsets, start_group_at
from riskpulse.online.scoring import ScoringWorker
from riskpulse.retraining.canary import GuardrailConfig
from riskpulse.retraining.faults import scaled_thresholds
from riskpulse.retraining.guard import BakeGuard
from riskpulse.simulator.pacing import UnpacedPacer
from riskpulse.simulator.sinks.kafka import KafkaStreamer, producer_config
from tests.helpers import tiny_config
from tests.integration.test_stream_recovery import _read, _tiny_scorer


def _produce(settings: Settings, seed: int) -> int:
    cfg = tiny_config(days=1, seed=seed)
    producer = Producer(producer_config(settings.kafka.bootstrap_servers, f"it-rb-{seed}"))
    stats = KafkaStreamer(cfg, producer, UnpacedPacer(), drain_labels=False).run()
    assert stats.failed == 0
    return int(stats.transactions)


def test_broken_promotion_is_rolled_back_and_the_scorer_follows(
    settings: Settings, tmp_path: Path, redis_namespace: str
) -> None:
    boot = settings.kafka.bootstrap_servers
    reg = Registry(tmp_path / "registry")
    rng = np.random.default_rng(0)
    good_scorer = _tiny_scorer(zoo.logreg(1.0), rng)
    ids: dict[str, str] = {}
    for name, scorer, stage in (
        ("good", good_scorer, Stage.CHAMPION),
        ("degraded", _tiny_scorer(zoo.hgb("hgb_t0", (Tier.T0,), max_iter=10), rng), Stage.DEGRADED),
    ):
        b = reg.register(scorer, {"model": name, "feature_spec_version": FEATURE_SPEC_VERSION})
        reg.promote(b.bundle_id, stage)
        ids[name] = b.bundle_id
    bad = reg.register(
        scaled_thresholds(good_scorer, 0.05),  # a broken config: flags far too much
        {"model": "bad", "feature_spec_version": FEATURE_SPEC_VERSION},
    ).bundle_id
    reg.promote(bad, Stage.CHAMPION, reason="it: broken promotion")
    assert reg.bake()["status"] == "baking"  # type: ignore[index]

    tag = uuid.uuid4().hex[:8]
    start = end_offsets(boot, [TXN_RAW.name, TXN_SCORED.name])
    group, guard_group = f"it-rb-scorer-{tag}", f"it-rb-guard-{tag}"
    start_group_at(boot, group, [tp for tp in start if tp.topic == TXN_RAW.name])
    start_group_at(boot, guard_group, [tp for tp in start if tp.topic == TXN_SCORED.name])

    worker = ScoringWorker(
        bootstrap=boot, redis_url=settings.redis.url, registry=reg.root, group=group,
        namespace=redis_namespace, idle_exit_s=20.0, reload_every_s=0.2,
    )  # fmt: skip
    assert worker.models.champion_id == bad
    guard = BakeGuard(
        bootstrap=boot, registry=reg.root, group=guard_group, offset_reset="earliest",
        cfg=GuardrailConfig(min_rows=500, check_every=250, bake_rows=1_000_000),
        poll_registry_s=0.2, idle_exit_s=30.0,
    )  # fmt: skip
    outcomes: list[dict[str, Any]] = []
    threads = [
        threading.Thread(target=worker.run, daemon=True),
        threading.Thread(target=lambda: outcomes.extend(guard.run(max_outcomes=1)), daemon=True),
    ]
    for t in threads:
        t.start()

    n1 = _produce(settings, seed=31)  # served by the broken champion
    deadline = time.time() + 90
    while not outcomes and time.time() < deadline:
        time.sleep(0.2)
    assert outcomes, "the guard reached no verdict"
    assert outcomes[0]["outcome"] == "rolled_back", outcomes[0]
    assert outcomes[0]["restored"] == ids["good"]
    assert reg.champion() == ids["good"]
    bake = reg.bake()
    assert bake is not None
    assert bake["status"] == "rolled_back"

    deadline = time.time() + 30  # the scorer follows the pointer between batches
    while worker.models.champion_id != ids["good"] and time.time() < deadline:
        time.sleep(0.1)
    assert worker.models.champion_id == ids["good"]
    n2 = _produce(settings, seed=32)  # produced after the rollback
    bodies = [orjson.loads(m.value()) for m in _read(settings, start, TXN_SCORED.name, n1 + n2)]
    worker._stop = True
    guard._stop = True
    for t in threads:
        t.join(timeout=30)
    versions = Counter(b["model_version"] for b in bodies if not b["degraded"])
    assert versions[bad] > 0  # the broken model really served
    assert versions[ids["good"]] >= n2 * 0.9  # and the sound one serves again
    assert len({b["txn_id"] for b in bodies}) >= n1 + n2
    history = [h["reason"] for h in reg.history()]
    assert any(r.startswith("rollback: bake guard") for r in history)


@pytest.fixture(autouse=True)
def _quiet_sklearn_warnings() -> None:
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
