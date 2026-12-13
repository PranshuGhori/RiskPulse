"""Chaos tests (ARCHITECTURE §10, Phase 8): kill or restart a component mid-stream.

Every service runs as its own OS process from the CLI, as in deployment:
- the T2 aggregator and two scorers in one consumer group;
- the simulator producer, paced at a fixed rate.

**Isolation:** each scenario uses a fresh Redis namespace and fresh consumer groups,
positioned at the topics' current end offsets. Only RiskPulse's own compose services are
restarted.

**Invariants checked for every scenario** (§10, ADR-0006, ADR-0017):
1. **No transaction is lost.** Every produced transaction appears on ``txn.scored``.
2. **No double counting.** For every transaction scored with Redis, the T0 and T1 features
   equal the reference engine's bit for bit, as float32.
3. **Replays re-emit the decision of record** (ADR-0032). A redelivered transaction's record
   equals its first record in every field but ``replayed``: score, decision, model and the
   full feature vector, T2 included.
4. **The Redis outage** is different by design (ADR-0017): degraded transactions are
   flagged and do not update T1. Velocity counts and amounts can therefore only undercount
   afterwards, never exceed the reference.

T2 is not compared. The stream is time-compressed, so T2 snapshots are stale by design
(OI-2).

Needs ``RISKPULSE_CHAOS=1`` and the core stack (``make up``). About 1 minute a scenario.
``make chaos`` writes ``build/chaos.json`` (override with ``CHAOS_OUT``). The committed
runs are ``reports/phase8/chaos.json`` and ``reports/final/chaos.json``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pytest
import redis
import yaml
from confluent_kafka import Consumer

from riskpulse.config.settings import get_settings
from riskpulse.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION, Tier, names_for
from riskpulse.infra.topics import TXN_RAW, TXN_SCORED
from riskpulse.online import keys
from riskpulse.online.kafka_util import end_offsets, start_group_at
from tests.helpers import SimRun, canonical_events, reference_features, tiny_config

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ["docker", "compose", "-f", str(ROOT / "infra" / "docker-compose.yml")]
RATE = 1_500  # events/s: a 20-40 s stream with room for the fault in the middle
# Committed reports are records and are never overwritten: reports/phase8/chaos.json is the
# Phase 8 run. ``make chaos`` writes to the path in RISKPULSE_CHAOS_OUT.
RESULTS = Path(os.environ.get("RISKPULSE_CHAOS_OUT", ROOT / "build" / "chaos.json"))
T2_RETENTION_S = 15 * 60  # AggregatorT2 default retention_ms

pytestmark = pytest.mark.skipif(not os.environ.get("RISKPULSE_CHAOS"), reason="chaos suite")

EXACT = [FEATURE_NAMES.index(n) for n in (*names_for(Tier.T0), *names_for(Tier.T1))]
MONOTONE = [FEATURE_NAMES.index(n) for n in (
    "card_count_10m", "card_count_1h", "card_count_24h", "card_small_count_10m",
    "card_distinct_merchants_1h", "card_log_amount_1h", "card_log_amount_24h",
)]  # fmt: skip
T0 = [FEATURE_NAMES.index(n) for n in names_for(Tier.T0)]
T2 = [FEATURE_NAMES.index(n) for n in names_for(Tier.T2)]


@dataclass
class Stream:
    """One scenario's run: the processes, and every ``txn.scored`` delivery received."""

    name: str
    dir: Path
    env: dict[str, str]
    ns: str
    group: str
    procs: dict[str, subprocess.Popen[bytes]] = field(default_factory=dict)
    deliveries: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    received_at: list[float] = field(default_factory=list)
    fault_at: float | None = None
    fault_seconds: float | None = None
    logs: list[Any] = field(default_factory=list)

    def cli(self, name: str, *args: str, env: dict[str, str] | None = None) -> None:
        fh = (self.dir / f"{name}.log").open("ab")
        self.logs.append(fh)
        exe = Path(sys.executable).parent / "riskpulse"
        self.procs[name] = subprocess.Popen(  # noqa: S603 - the project's own CLI
            [str(exe), *args], cwd=ROOT, env=env or self.env, stdout=fh, stderr=fh
        )

    def t2(self) -> None:
        ckpt = str(self.dir / "t2.pkl")
        self.cli("t2", "stream", "t2", "--namespace", self.ns, "--start", "latest",
                 "--group", f"{self.group}-t2", "--checkpoint", ckpt)  # fmt: skip

    def scorer(self, i: int) -> None:
        env = {**self.env, "RISKPULSE_OBSERVABILITY__METRICS_PORT": str(9130 + i)}
        self.cli(f"scorer{i}", "stream", "score", "--namespace", self.ns, "--group",
                 self.group, "--batch-max", "200", env=env)  # fmt: skip


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    cfg = tiny_config(name="chaos", days=5)
    path = tmp_path_factory.mktemp("chaos") / "chaos.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    txns, labels = canonical_events(SimRun(cfg))
    ref = reference_features(txns, labels)
    by_id = {t.txn_id: np.asarray(r, dtype=np.float32) for t, r in zip(txns, ref, strict=True)}
    return {"config": str(path), "ref": by_id}


@pytest.fixture(scope="module", autouse=True)
def results() -> Iterator[dict[str, Any]]:
    out: dict[str, Any] = {}
    yield out
    if not out:
        return
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS.exists() and "reports" in RESULTS.parts:
        raise FileExistsError(f"{RESULTS} is a committed record; choose a new CHAOS_OUT")
    RESULTS.write_text(json.dumps({"rate_events_per_s": RATE, "scenarios": out}, indent=2) + "\n")


def _compose(*args: str) -> float:
    t = time.perf_counter()
    subprocess.run([*COMPOSE, *args], check=True, capture_output=True, cwd=ROOT)  # noqa: S603
    return time.perf_counter() - t


def run_stream(
    name: str, dataset: dict[str, Any], tmp: Path, fault: Callable[[Stream], object]
) -> Stream:
    s = get_settings()
    boot = s.kafka.bootstrap_servers
    stamp = uuid.uuid4().hex[:10]
    st = Stream(name, tmp, {**os.environ, "PYTHONPATH": str(ROOT / "src")},
                f"{FEATURE_SPEC_VERSION}/chaos-{stamp}", f"chaos-{stamp}")  # fmt: skip
    start = end_offsets(boot, [TXN_RAW.name, TXN_SCORED.name])
    start_group_at(boot, st.group, [tp for tp in start if tp.topic == TXN_RAW.name])
    start_group_at(boot, f"{st.group}-sink", [tp for tp in start if tp.topic == TXN_SCORED.name])
    st.t2()
    st.scorer(0)
    st.scorer(1)
    time.sleep(8.0)  # model load, script load, group join
    for n, p in st.procs.items():
        assert p.poll() is None, f"{n} exited early: {(tmp / f'{n}.log').read_text()[-2000:]}"
    sink = Consumer({"bootstrap.servers": boot, "group.id": f"{st.group}-sink",
                     "enable.auto.commit": False, "auto.offset.reset": "earliest"})  # fmt: skip
    sink.subscribe([TXN_SCORED.name])
    expected = len(dataset["ref"])
    st.cli("producer", "sim", "stream", "--config", dataset["config"], "--rate", str(RATE))
    deadline = time.time() + 300
    try:
        while time.time() < deadline and len(st.deliveries) < expected:
            for msg in sink.consume(500, 0.2):
                if msg.error():
                    continue
                body = orjson.loads(msg.value() or b"{}")
                if body.get("txn_id") not in dataset["ref"]:
                    continue  # another run's record on the shared topic
                body["_seq"] = len(st.received_at)  # global arrival order
                st.deliveries.setdefault(body["txn_id"], []).append(body)
                st.received_at.append(time.time())
            if st.fault_at is None and len(st.deliveries) >= expected // 3:
                st.fault_at = time.time()
                fault(st)
                st.fault_seconds = round(time.time() - st.fault_at, 2)
    finally:
        sink.close()
        _teardown(st, s.redis.url)
    return st


def _replay_event_time_lags(st: Stream) -> list[float]:
    order = sorted((d["_seq"], d) for ds in st.deliveries.values() for d in ds)
    newest = float("-inf")
    lags: list[float] = []
    for _, d in order:
        ts = datetime.fromisoformat(d["event_ts"]).timestamp()
        first = st.deliveries[d["txn_id"]][0]
        if d is not first:
            lags.append(round(newest - ts, 1))
        newest = max(newest, ts)
    return lags


def _teardown(st: Stream, redis_url: str) -> None:
    """Stop the processes (TERM, then KILL), close their logs, drop the run's Redis keys."""
    for p in st.procs.values():
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
    for p in st.procs.values():
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    for fh in st.logs:
        fh.close()
    r = redis.Redis.from_url(redis_url)
    for k in r.scan_iter(match=f"{keys.prefix(st.ns)}*", count=5_000):
        r.delete(k)


def _record(body: dict[str, Any]) -> dict[str, Any]:
    """A ``txn.scored`` record without its replay flag and this test's arrival number."""
    return {k: v for k, v in body.items() if k not in ("replayed", "_seq")}


def check(st: Stream, dataset: dict[str, Any], *, redis_outage: bool = False) -> dict[str, Any]:
    ref: dict[str, np.ndarray] = dataset["ref"]
    lost = [t for t in ref if t not in st.deliveries]
    redelivered = sum(len(v) > 1 for v in st.deliveries.values())
    degraded = mismatched = over = inconsistent = t2_changed = decision_changed = 0
    not_identical = 0
    t2_first_ref = t2_last_ref = 0
    for tid, ds in st.deliveries.items():
        full = [d for d in ds if not d["degraded"]]
        degraded += not full
        if redis_outage and not full:  # degraded: T0 is still computed exactly
            mismatched += bool(
                (np.asarray(ds[0]["features"], dtype=np.float32)[T0] != ref[tid][T0]).any()
            )
        if full:
            f0 = np.asarray(full[0]["features"], dtype=np.float32)
            for d in full[1:]:
                f = np.asarray(d["features"], dtype=np.float32)
                # ADR-0006: a replay returns the stored T0+T1 answer, bit for bit. T2 is
                # read live, so a later delivery may see a newer T2 version (reported).
                inconsistent += bool(f[EXACT].tobytes() != f0[EXACT].tobytes())
                t2_changed += bool(f[T2].tobytes() != f0[T2].tobytes())
                decision_changed += d["decision"] != full[0]["decision"]
                not_identical += _record(d) != _record(full[0])
            if len(full) > 1:  # does a refreshed T2 move towards the reference?
                t2_first_ref += bool((f0[T2] == ref[tid][T2]).all())
                t2_last_ref += bool(
                    (np.asarray(full[-1]["features"], dtype=np.float32)[T2] == ref[tid][T2]).all()
                )
            if redis_outage:
                mismatched += bool((f0[T0] != ref[tid][T0]).any())
                over += bool((f0[MONOTONE] > ref[tid][MONOTONE]).any())
            else:
                mismatched += bool((f0[EXACT] != ref[tid][EXACT]).any())
    lags = _replay_event_time_lags(st)
    t = np.asarray(sorted(st.received_at))
    after = t[t > (st.fault_at or 0)]
    gaps = np.diff(t)
    return {
        "transactions": len(ref), "lost": len(lost), "redelivered": redelivered,
        "degraded": degraded, "feature_mismatches": mismatched, "over_reference": over,
        "inconsistent_redeliveries": inconsistent, "redeliveries_with_newer_t2": t2_changed,
        "redeliveries_with_changed_decision": decision_changed,
        "redeliveries_not_identical_to_first": not_identical,
        "redelivered_t2_equal_to_reference": {"first": t2_first_ref, "last": t2_last_ref},
        # event time the stream had advanced past a transaction when its replay arrived;
        # beyond T2's 15-minute version retention the read is an approximation (overrun)
        "replay_event_time_lag_s": {"min": min(lags), "max": max(lags)} if lags else None,
        "replays_beyond_t2_retention": sum(lag > T2_RETENTION_S for lag in lags),
        "fault_action_seconds": st.fault_seconds,
        "first_record_after_fault_s": round(float(after[0] - st.fault_at), 2)
        if len(after) and st.fault_at else None,
        "longest_gap_s": round(float(gaps.max()), 2) if len(gaps) else None,
        "wall_s": round(float(t[-1] - t[0]), 1) if len(t) else None,
    }  # fmt: skip


def test_scorer_killed_mid_stream(dataset: dict[str, Any], tmp_path: Path,
                                  results: dict[str, Any]) -> None:  # fmt: skip
    def fault(st: Stream) -> None:
        st.procs["scorer0"].kill()  # SIGKILL: no commit, no flush
        st.procs["scorer0"].wait()
        st.scorer(0)  # a replacement joins the group

    r = check(run_stream("scorer_kill", dataset, tmp_path, fault), dataset)
    results["scorer_sigkill"] = r
    assert r["lost"] == 0
    assert r["feature_mismatches"] == 0
    assert r["inconsistent_redeliveries"] == 0
    assert r["redeliveries_not_identical_to_first"] == 0  # ADR-0032


def test_t2_aggregator_killed_mid_stream(dataset: dict[str, Any], tmp_path: Path,
                                         results: dict[str, Any]) -> None:  # fmt: skip
    def fault(st: Stream) -> None:
        st.procs["t2"].kill()
        st.procs["t2"].wait()
        time.sleep(3.0)  # scoring must not wait for it
        st.t2()  # resumes from its checkpoint

    r = check(run_stream("t2_kill", dataset, tmp_path, fault), dataset)
    results["t2_sigkill"] = r
    assert r["lost"] == 0
    assert r["degraded"] == 0  # T2 is not on the critical path
    assert r["feature_mismatches"] == 0


def test_broker_restarted_mid_stream(dataset: dict[str, Any], tmp_path: Path,
                                     results: dict[str, Any]) -> None:  # fmt: skip
    r = check(run_stream("broker_restart", dataset, tmp_path,
                         lambda st: _compose("restart", "kafka")), dataset)  # fmt: skip
    results["broker_restart"] = r
    assert r["lost"] == 0
    assert r["feature_mismatches"] == 0
    assert r["inconsistent_redeliveries"] == 0
    assert r["redeliveries_not_identical_to_first"] == 0  # ADR-0032


def test_redis_restarted_mid_stream(dataset: dict[str, Any], tmp_path: Path,
                                    results: dict[str, Any]) -> None:  # fmt: skip
    st = run_stream("redis_restart", dataset, tmp_path, lambda st: _compose("restart", "redis"))
    r = check(st, dataset, redis_outage=True)
    results["redis_restart"] = r
    assert r["lost"] == 0  # scored degraded instead of stalling
    assert r["feature_mismatches"] == 0  # T0 is exact even when degraded
    assert r["over_reference"] == 0  # undercount allowed (ADR-0017), double count never
