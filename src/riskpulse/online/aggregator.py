"""T2 aggregator service: Kafka → :class:`~riskpulse.online.t2.T2Aggregator` → Redis.

Event-time watermark (the Structured Streaming / Flink model, ADR-0016):

* every assigned partition of ``txn.raw`` and ``txn.labels`` is time-ordered, because the
  producer emits in event-time order;
* a partition that still has unread data bounds the watermark by the newest timestamp read
  from it; a partition that is caught up (position at its high-water mark) is *idle* and
  bounds it only by ``max_seen - allowed_lateness``;
* the aggregator publishes every snapshot boundary up to the watermark.

Fault tolerance: the aggregator's whole state and the Kafka positions are checkpointed
together (atomic file replace). After a crash it loads the checkpoint, moves the Redis
watermark *back* to the checkpoint's (readers then treat newer snapshots as not yet
published, which is conservative), seeks to the checkpointed positions and replays.
Replayed boundaries produce byte-identical versions, so the re-writes are idempotent.

Scale-out: one instance consumes every partition. Sharding by entity is the path beyond a
single process (Phase 7); entity sharding is not aligned with the card-keyed partitions.
"""

from __future__ import annotations

import os
import pickle
import signal
import tempfile
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import redis
from confluent_kafka import OFFSET_BEGINNING, Consumer, Message, TopicPartition
from pydantic import ValidationError

from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.infra.topics import TXN_LABELS, TXN_RAW
from riskpulse.observability.logging import get_logger
from riskpulse.online import metrics as m
from riskpulse.online.events import decode_label, decode_txn
from riskpulse.online.store import publish_t2, reset_watermark
from riskpulse.online.t2 import T2Aggregator

log = get_logger(__name__)

CHECKPOINT_VERSION = 1


class PartitionClock:
    """Per-partition event-time progress and idleness → a watermark.

    A partition with unread data bounds the watermark by its newest timestamp. A caught-up
    (idle) partition bounds it by ``settled_newest - allowed_lateness``, where
    ``settled_newest`` is the newest timestamp seen on *any* partition at least
    ``idle_grace_s`` of **wall** time ago.

    Why the wall-clock grace: an idle-looking partition can still have a record in flight
    (producer linger, an in-progress fetch). That race lasts milliseconds of wall time, and
    in a time-compressed replay a few milliseconds are many seconds of event time, far
    beyond any event-time lateness allowance. The producer emits in event-time order, so a
    record older than ``settled_newest`` was produced before a record that arrived at least
    ``idle_grace_s`` ago; with the grace above the cross-partition delivery skew it has
    arrived too. In real time the grace costs ``idle_grace_s`` of freshness (50 ms of a
    5 s budget); it holds at any replay speed.
    """

    def __init__(
        self,
        allowed_lateness_ms: int,
        idle_grace_s: float = 0.05,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.lateness = allowed_lateness_ms
        self.grace = idle_grace_s
        self.clock = clock
        self.max_ts: dict[tuple[str, int], int] = {}
        self.caught_up: dict[tuple[str, int], bool] = {}
        self._newest = -(1 << 62)
        self._history: deque[tuple[float, int]] = deque()  # (wall, newest), newest rising

    def observe(self, tp: tuple[str, int], ts: int) -> None:
        if ts > self.max_ts.get(tp, -(1 << 62)):
            self.max_ts[tp] = ts
        if ts > self._newest:
            self._newest = ts
            self._history.append((self.clock(), ts))

    def _settled_newest(self) -> int | None:
        cutoff = self.clock() - self.grace
        h = self._history
        while len(h) > 1 and h[1][0] <= cutoff:  # keep the newest entry at or before cutoff
            h.popleft()
        return h[0][1] if h and h[0][0] <= cutoff else None

    def watermark(self, partitions: list[tuple[str, int]]) -> int | None:
        if not self.max_ts:
            return None
        settled = self._settled_newest()
        bounds = []
        for tp in partitions:
            own = self.max_ts.get(tp)
            if self.caught_up.get(tp, False) and settled is not None:
                bounds.append(max(own if own is not None else settled, settled - self.lateness))
            elif own is not None:
                bounds.append(own)
            else:
                return None  # a partition with no timestamp yet, and not known to be idle
        return min(bounds) if bounds else None


class AggregatorService:
    def __init__(
        self,
        *,
        bootstrap: str,
        redis_url: str,
        checkpoint: Path,
        namespace: str = FEATURE_SPEC_VERSION,
        group: str = "riskpulse-t2",
        retention_ms: int | None = 15 * 60_000,
        allowed_lateness_ms: int = 2_000,
        checkpoint_every_s: float = 30.0,
        batch_max: int = 5_000,
        poll_timeout_s: float = 0.005,
        idle_grace_s: float = 0.05,
        start: str = "earliest",
        idle_exit_s: float | None = None,
    ) -> None:
        if not namespace.startswith(FEATURE_SPEC_VERSION):
            raise ValueError(f"namespace {namespace!r} must start with {FEATURE_SPEC_VERSION}")
        self.redis = redis.Redis.from_url(redis_url)
        self.namespace = namespace
        self.checkpoint_path = checkpoint
        self.checkpoint_every_s = checkpoint_every_s
        self.batch_max = batch_max
        self.poll_timeout_s = poll_timeout_s
        self.idle_exit_s = idle_exit_s
        self.clock = PartitionClock(allowed_lateness_ms, idle_grace_s)
        self.consumer = Consumer(
            {
                "bootstrap.servers": bootstrap,
                "group.id": group,  # offsets are committed for lag monitoring only
                "enable.auto.commit": False,
                "auto.offset.reset": start,
                "fetch.wait.max.ms": 10,
            }
        )
        self.positions: dict[tuple[str, int], int] = {}
        state = self._load()
        if state is None:
            self.agg = T2Aggregator(retention_ms=retention_ms, spec=namespace)
        else:
            self.agg, self.positions = state["agg"], state["positions"]
            reset_watermark(self.redis, self.agg.published, namespace)
            log.info("checkpoint_restored", published=self.agg.published,
                     partitions=len(self.positions))  # fmt: skip
        self.partitions = self._assign(start)
        self._stop = False

    # ------------------------------------------------------------------ checkpoint
    def _load(self) -> dict[str, Any] | None:
        if not self.checkpoint_path.exists():
            return None
        data: dict[str, Any] = pickle.loads(self.checkpoint_path.read_bytes())  # noqa: S301 - our own file
        if data.get("version") != CHECKPOINT_VERSION or data.get("namespace") != self.namespace:
            raise RuntimeError(
                f"checkpoint {self.checkpoint_path} is for another namespace/version"
            )
        return data

    def save_checkpoint(self) -> None:
        t = time.perf_counter()
        blob = pickle.dumps(
            {"version": CHECKPOINT_VERSION, "namespace": self.namespace,
             "agg": self.agg, "positions": dict(self.positions)},
            protocol=pickle.HIGHEST_PROTOCOL,
        )  # fmt: skip
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.checkpoint_path.parent, prefix=".ckpt-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(blob)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.checkpoint_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        offsets = [TopicPartition(t_, p, o) for (t_, p), o in self.positions.items()]
        if offsets:
            self.consumer.commit(offsets=offsets, asynchronous=True)
        m.T2_CHECKPOINT.observe(time.perf_counter() - t)

    # ------------------------------------------------------------------ kafka
    def _assign(self, start: str) -> list[tuple[str, int]]:
        md = self.consumer.list_topics(timeout=10)
        tps = [
            (topic, p)
            for topic in (TXN_RAW.name, TXN_LABELS.name)
            for p in sorted(md.topics[topic].partitions)
        ]
        assignment = []
        for tp in tps:
            if tp in self.positions:
                assignment.append(TopicPartition(tp[0], tp[1], self.positions[tp]))
            elif start == "earliest":
                assignment.append(TopicPartition(tp[0], tp[1], OFFSET_BEGINNING))
            else:
                _, high = self.consumer.get_watermark_offsets(TopicPartition(*tp), timeout=10)
                assignment.append(TopicPartition(tp[0], tp[1], high))
                self.positions[tp] = high
        self.consumer.assign(assignment)
        return tps

    def _refresh_idleness(self, *, query_broker: bool) -> None:
        """Mark partitions whose consumed position has reached the end of the log.

        The cached high watermark comes with every fetch response, so checking it costs no
        broker round trip and runs on every loop iteration: idleness is detected within one
        fetch (``fetch.wait.max.ms``), not within a polling period. A partition without a
        cached value (nothing fetched yet) is resolved by the periodic broker query.
        """
        for tp in self.partitions:
            tpo = TopicPartition(*tp)
            _, high = self.consumer.get_watermark_offsets(tpo, cached=True)
            if high < 0 and query_broker:
                _, high = self.consumer.get_watermark_offsets(tpo, timeout=5)
            if high >= 0:
                self.clock.caught_up[tp] = self.positions.get(tp, 0) >= high

    # ------------------------------------------------------------------ loop
    def install_signal_handlers(self) -> None:
        def _h(signum: int, _f: FrameType | None) -> None:
            log.info("shutdown_requested", signal=signum)
            self._stop = True

        signal.signal(signal.SIGTERM, _h)
        signal.signal(signal.SIGINT, _h)

    def ingest(self, msgs: list[Message]) -> None:
        for msg in msgs:
            if msg.error():
                continue
            topic, part = msg.topic() or "", msg.partition() or 0
            try:
                if topic == TXN_RAW.name:
                    e: Any = decode_txn(msg.value() or b"")[0]
                    m.T2_EVENTS.labels("txn").inc()
                else:
                    e = decode_label(msg.value() or b"")
                    m.T2_EVENTS.labels("label").inc()
            except ValidationError:
                continue  # the scorer dead-letters invalid transactions
            late_before = self.agg.late_events
            self.agg.add(e)
            if self.agg.late_events != late_before:
                m.T2_LATE.inc()
            self.clock.observe((topic, part), e.ts)
            self.positions[(topic, part)] = (msg.offset() or 0) + 1

    def publish(self, watermark: int | None) -> None:
        if watermark is None:
            return
        t = time.perf_counter()
        writes, wm = self.agg.advance(watermark)
        if wm is not None:
            publish_t2(self.redis, writes, wm, self.namespace)
            m.T2_WRITES.inc(len(writes))
            m.T2_WATERMARK.set(wm / 1000.0)
        m.T2_PUBLISH.observe(time.perf_counter() - t)

    def flush_all(self) -> None:
        """Publish everything buffered (end of a bounded replay; tests and benchmarks)."""
        newest = max(self.clock.max_ts.values(), default=None)
        if newest is not None:
            self.publish(newest + self.agg.period)

    def run(self) -> None:
        log.info("t2_started", namespace=self.namespace, partitions=len(self.partitions))
        last_ckpt = last_idle = time.monotonic()
        last_data = time.monotonic()
        while not self._stop:
            msgs = self.consumer.consume(self.batch_max, self.poll_timeout_s)
            now = time.monotonic()
            if msgs:
                self.ingest(msgs)
                last_data = now
            slow = now - last_idle >= 1.0
            self._refresh_idleness(query_broker=slow)
            if slow:
                last_idle = now
            self.publish(self.clock.watermark(self.partitions))
            if now - last_ckpt >= self.checkpoint_every_s:
                self.save_checkpoint()
                last_ckpt = now
            if self.idle_exit_s and not msgs and now - last_data > self.idle_exit_s:
                self.flush_all()
                break
        self.save_checkpoint()
        self.consumer.close()
        log.info("t2_stopped", published=self.agg.published, late=self.agg.late_events)
