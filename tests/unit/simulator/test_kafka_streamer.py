"""Streaming sink behaviour, tested against an in-memory fake producer (no broker needed)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import orjson
import pytest

from riskpulse.simulator.pacing import RatePacer, SpeedupPacer, UnpacedPacer
from riskpulse.simulator.sinks.kafka import KafkaStreamer, StreamStats, prefetch, producer_config
from tests.helpers import tiny_config


@dataclass
class _Msg:
    _topic: str

    def topic(self) -> str:
        return self._topic

    def latency(self) -> float:
        return 0.001


@dataclass
class FakeProducer:
    sent: list[tuple[str, bytes, dict[str, Any], int]] = field(default_factory=list)
    _callbacks: list[tuple[Callable[..., None], _Msg]] = field(default_factory=list)
    fail_topic: str | None = None

    def produce(self, topic: str, *, value: bytes, key: bytes, timestamp: int,
                headers: Any, on_delivery: Callable[..., None]) -> None:  # fmt: skip
        self.sent.append((topic, key, orjson.loads(value), timestamp))
        self._callbacks.append((on_delivery, _Msg(topic)))

    def poll(self, timeout: float = 0) -> int:
        n = len(self._callbacks)
        for cb, msg in self._callbacks:
            cb("boom" if msg.topic() == self.fail_topic else None, msg)
        self._callbacks.clear()
        return n

    def flush(self, timeout: float = 0) -> int:
        self.poll()
        return 0


def _stream(**kwargs: Any) -> tuple[FakeProducer, KafkaStreamer]:
    producer = FakeProducer()
    s = KafkaStreamer(tiny_config(days=kwargs.pop("days", 12)), producer, UnpacedPacer(), **kwargs)  # type: ignore[arg-type]
    s.run()
    return producer, s


def test_transactions_and_labels_interleaved_in_event_time() -> None:
    producer, s = _stream()
    ts = [m[3] for m in producer.sent]
    labels = [m for m in producer.sent if m[0] == "txn.labels"]
    txns = [m for m in producer.sent if m[0] == "txn.raw"]
    assert txns
    assert labels
    # Everything up to the end-of-simulation label drain arrives in timestamp order.
    last_txn_index = max(i for i, m in enumerate(producer.sent) if m[0] == "txn.raw")
    head = ts[: last_txn_index + 1]
    assert head == sorted(head)
    assert s.stats.delivered == len(producer.sent)
    assert s.stats.failed == 0


def test_every_label_is_emitted_after_its_transaction() -> None:
    producer, _ = _stream()
    position = {m[2]["txn_id"]: i for i, m in enumerate(producer.sent) if m[0] == "txn.raw"}
    for i, m in enumerate(producer.sent):
        if m[0] == "txn.labels":
            assert position[m[2]["txn_id"]] < i


def test_keys_follow_topic_specs() -> None:
    producer, _ = _stream(days=3)
    for topic, key, body, _ in producer.sent:
        expected = body["card_id"] if topic == "txn.raw" else body["txn_id"]
        assert key == expected.encode()


def test_resume_with_skip_reproduces_the_tail_exactly() -> None:
    """Crash recovery: a restarted producer that skips N events emits exactly the
    remainder of the original stream, with identical ids, which downstream de-duplicates."""
    full, _ = _stream(days=4)
    n = len(full.sent) // 3
    resumed, s = _stream(days=4, skip_events=n)
    assert s.stats.skipped == n
    assert resumed.sent == full.sent[n:]


def test_max_events_limit() -> None:
    producer, s = _stream(days=4, max_events=100)
    assert len(producer.sent) == 100
    assert s.stats.transactions + s.stats.labels == 100


def test_delivery_failures_are_counted() -> None:
    producer = FakeProducer(fail_topic="txn.raw")
    s = KafkaStreamer(tiny_config(days=1), producer, UnpacedPacer(), max_events=50)  # type: ignore[arg-type]
    stats = s.run()
    assert stats.failed == stats.transactions > 0


def test_stop_flag_halts_stream() -> None:
    producer = FakeProducer()
    s = KafkaStreamer(tiny_config(days=3), producer, UnpacedPacer())  # type: ignore[arg-type]
    s.stop()
    assert s.run().transactions == 0


def test_producer_config_is_idempotent() -> None:
    cfg = producer_config("localhost:9092", "x")
    assert cfg["enable.idempotence"] is True
    assert cfg["acks"] == "all"


def test_rate_pacer_holds_rate() -> None:
    import time  # noqa: PLC0415

    pacer = RatePacer(2000)
    t0 = time.perf_counter()
    for _ in range(200):
        pacer.wait(0)
    elapsed = time.perf_counter() - t0
    assert 0.08 < elapsed < 0.5  # nominal 0.1 s


def test_speedup_pacer_follows_event_time() -> None:
    import time  # noqa: PLC0415

    pacer = SpeedupPacer(speedup=10_000)  # 1,000 s of event time takes about 0.1 s
    t0 = time.perf_counter()
    for ev in range(0, 1_000_001, 100_000):
        pacer.wait(ev)
    assert 0.08 < time.perf_counter() - t0 < 0.5


@pytest.mark.parametrize("bad", [0, -1])
def test_pacers_reject_nonpositive(bad: float) -> None:
    with pytest.raises(ValueError, match="must be > 0"):
        RatePacer(bad)
    with pytest.raises(ValueError, match="must be > 0"):
        SpeedupPacer(bad)


def test_ack_latency_percentiles() -> None:
    stats = StreamStats(ack_latency_ms=[float(i) for i in range(1, 101)])
    assert stats.ack_latency_percentile(50) == 50.0
    assert stats.ack_latency_percentile(99) == 99.0
    assert StreamStats().ack_latency_percentile(99) is None


def test_warmup_window_excludes_early_latencies() -> None:
    producer = FakeProducer()
    s = KafkaStreamer(tiny_config(days=1), producer, UnpacedPacer(), max_events=50, warmup_s=3600)  # type: ignore[arg-type]
    assert s.run().ack_latency_ms == []
    producer2 = FakeProducer()
    s2 = KafkaStreamer(tiny_config(days=1), producer2, UnpacedPacer(), max_events=50, warmup_s=0)  # type: ignore[arg-type]
    assert len(s2.run().ack_latency_ms) == 50


def test_prefetch_preserves_order_and_propagates_errors() -> None:
    items = [([], [(i, b"k", b"v")]) for i in range(10)]
    assert list(prefetch(iter(items), threading.Event())) == items

    def boom():  # type: ignore[no-untyped-def]
        yield ([], [])
        raise RuntimeError("generator failed")

    with pytest.raises(RuntimeError, match="generator failed"):
        list(prefetch(boom(), threading.Event()))


def test_prefetch_stops_when_consumer_breaks_early() -> None:
    def endless():  # type: ignore[no-untyped-def]
        i = 0
        while True:
            yield ([], [(i, b"k", b"v")])
            i += 1

    for n, _ in enumerate(prefetch(endless(), threading.Event())):
        if n == 3:
            break  # the worker thread must not hang the test
