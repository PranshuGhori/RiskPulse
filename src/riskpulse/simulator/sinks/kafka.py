"""Streaming sink: replay the simulation into Kafka in event-time order.

Transactions go to ``txn.raw`` (key ``card_id``). Labels go to ``txn.labels`` (key ``txn_id``)
when the simulated clock passes their ``label_ts``, so consumers see labels arrive days
after their transactions, as they would in production.

**Delivery guarantees.** The producer is idempotent (``enable.idempotence``, which implies
``acks=all``), so broker-side retries never create duplicates within a session. A restarted
producer regenerates the same deterministic stream and can skip events it has already sent
(``skip_events``). Anything re-sent carries the same ``txn_id``, and downstream consumers
de-duplicate on it (ARCHITECTURE §10, "Replay safety").

**Serialisation.** Events are serialised straight from the Arrow columns with ``orjson``,
without building per-event Pydantic objects; that validation costs about 10 µs per event.
The producer trusts its own typed output, and *consumers* validate. A contract test checks
that the produced bytes parse as ``TransactionEvent``.
"""

from __future__ import annotations

import heapq
import math
import queue
import signal
import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from types import FrameType
from typing import Any

import numpy as np
import orjson
import pyarrow as pa
from confluent_kafka import KafkaError, Message, Producer
from prometheus_client import Counter, Gauge, Histogram

from riskpulse.infra.topics import TXN_LABELS, TXN_RAW
from riskpulse.observability.logging import get_logger
from riskpulse.observability.metrics import LATENCY_BUCKETS_S
from riskpulse.schemas.events import SCHEMA_VERSION
from riskpulse.simulator.config import SimulatorConfig
from riskpulse.simulator.engine import Simulator
from riskpulse.simulator.output import Formatter
from riskpulse.simulator.pacing import Pacer, UnpacedPacer

log = get_logger(__name__)

EVENTS = Counter("riskpulse_sim_events_produced_total", "Events handed to the producer", ["topic"])
DELIVERED = Counter("riskpulse_sim_events_delivered_total", "Events acked by Kafka", ["topic"])
FAILED = Counter("riskpulse_sim_delivery_failures_total", "Events Kafka failed to ack", ["topic"])
DELIVERY_LATENCY = Histogram(
    "riskpulse_sim_delivery_latency_seconds",
    "Time from produce() to broker acknowledgement",
    buckets=LATENCY_BUCKETS_S,
)
SIM_CLOCK = Gauge("riskpulse_sim_event_time_seconds", "Event time of the last produced event")


def producer_config(bootstrap_servers: str, client_id: str) -> dict[str, Any]:
    return {
        "bootstrap.servers": bootstrap_servers,
        "client.id": client_id,
        "enable.idempotence": True,  # implies acks=all, bounded in-flight, retries
        "acks": "all",
        "compression.type": "lz4",
        "linger.ms": 5,
        "batch.size": 256 * 1024,
        "queue.buffering.max.messages": 500_000,
        "queue.buffering.max.kbytes": 256 * 1024,
        "delivery.timeout.ms": 120_000,
    }


@dataclass(slots=True)
class StreamStats:
    transactions: int = 0
    labels: int = 0
    skipped: int = 0
    delivered: int = 0
    failed: int = 0
    wall_seconds: float = 0.0
    # Broker ack latencies (ms), excluding the warm-up window (connection setup and
    # idempotent-producer initialisation), which would otherwise dominate short runs.
    ack_latency_ms: list[float] = field(default_factory=list)

    @property
    def events_per_second(self) -> float:
        return (self.transactions + self.labels) / self.wall_seconds if self.wall_seconds else 0.0

    def ack_latency_percentile(self, q: float) -> float | None:
        if not self.ack_latency_ms:
            return None
        data = sorted(self.ack_latency_ms)
        return data[min(len(data) - 1, max(0, math.ceil(q / 100 * len(data)) - 1))]


def _txn_records(table: pa.Table) -> Iterator[tuple[int, bytes, bytes]]:
    """Yield (event_ts_ms, key, json) for every transaction row."""
    cols = {name: table.column(name).to_pylist() for name in table.column_names}
    ts_ms = table.column("event_ts").cast(pa.int64()).to_numpy()
    iso = np.datetime_as_string(ts_ms.astype("datetime64[ms]"), unit="ms")
    for i in range(table.num_rows):
        card = cols["card_id"][i]
        body = {
            "schema_version": SCHEMA_VERSION,
            "event_type": "transaction",
            "txn_id": cols["txn_id"][i],
            "event_ts": f"{iso[i]}Z",
            "card_id": card,
            "customer_id": cols["customer_id"][i],
            "merchant_id": cols["merchant_id"][i],
            "mcc": cols["mcc"][i],
            "amount_cents": cols["amount_cents"][i],
            "currency": cols["currency"][i],
            "channel": cols["channel"][i],
            "lat": cols["lat"][i],
            "lon": cols["lon"][i],
            "issuer_country": cols["issuer_country"][i],
            "merchant_country": cols["merchant_country"][i],
            "device_id": cols["device_id"][i],
            "ip_address": cols["ip_address"][i],
        }
        yield int(ts_ms[i]), card.encode(), orjson.dumps(body)


def _label_records(table: pa.Table) -> list[tuple[int, bytes, bytes]]:
    ts_ms = table.column("label_ts").cast(pa.int64()).to_numpy()
    iso = np.datetime_as_string(ts_ms.astype("datetime64[ms]"), unit="ms")
    txn_ids = table.column("txn_id").to_pylist()
    cards = table.column("card_id").to_pylist()
    merchants = table.column("merchant_id").to_pylist()
    out = []
    for i in range(table.num_rows):
        body = {
            "schema_version": SCHEMA_VERSION,
            "event_type": "label",
            "txn_id": txn_ids[i],
            "card_id": cards[i],
            "merchant_id": merchants[i],
            "label_ts": f"{iso[i]}Z",
            "is_fraud": True,
            "source": "chargeback",
        }
        out.append((int(ts_ms[i]), txn_ids[i].encode(), orjson.dumps(body)))
    return out


SENT_AT_HEADER = "sent_at_us"

Record = tuple[int, bytes, bytes]  # (timestamp ms, key, value)
# (labels generated today, a slice of today's transactions). Labels ride on the first slice.
DayRecords = tuple[list[Record], list[Record]]
CHUNK = 5_000  # bounds prefetch memory to depth * CHUNK serialised events


class _Failure:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


def prefetch(
    items: Iterable[DayRecords], stop: threading.Event, depth: int = 2
) -> Iterator[DayRecords]:
    """Produce items on a background thread so the consumer never stalls on generation.

    Without this, the stream pauses at every day boundary while a whole day is generated
    and serialised (~80k events), and a rate pacer then bursts to catch up. That
    distorts both the offered load and the measured broker latency.
    Exceptions raised by the producer thread are re-raised in the consumer.
    """
    q: queue.Queue[DayRecords | _Failure | None] = queue.Queue(maxsize=depth)
    done = threading.Event()

    def put(item: DayRecords | _Failure | None) -> bool:
        while not (done.is_set() or stop.is_set()):
            try:
                q.put(item, timeout=0.1)
            except queue.Full:
                continue
            return True
        return False

    def worker() -> None:
        try:
            for item in items:
                if not put(item):
                    return
        except BaseException as exc:  # noqa: BLE001 - forwarded to the consuming thread
            put(_Failure(exc))
            return
        put(None)

    thread = threading.Thread(target=worker, name="sim-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = q.get(timeout=0.1)
            except queue.Empty:
                if stop.is_set() or (not thread.is_alive() and q.empty()):
                    return
                continue
            if item is None:
                return
            if isinstance(item, _Failure):
                raise item.exc
            yield item
    finally:
        done.set()


class KafkaStreamer:
    def __init__(
        self,
        cfg: SimulatorConfig,
        producer: Producer,
        pacer: Pacer,
        *,
        max_events: int | None = None,
        skip_events: int = 0,
        drain_labels: bool = True,
        warmup_s: float = 1.0,
        prefetch: bool = True,
    ) -> None:
        self.cfg = cfg
        self.producer = producer
        self.pacer = pacer
        self.max_events = max_events
        self.skip_events = skip_events
        self.drain_labels = drain_labels
        self.stats = StreamStats()
        self.warmup_s = warmup_s
        self.prefetch = prefetch
        self._t0 = time.perf_counter()
        self._stop = threading.Event()

    def install_signal_handlers(self) -> None:
        def _handler(signum: int, _frame: FrameType | None) -> None:
            log.info("shutdown_requested", signal=signal.Signals(signum).name)
            self._stop.set()

        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)

    def stop(self) -> None:
        self._stop.set()

    def _on_delivery(self, err: KafkaError | None, msg: Message) -> None:
        topic = msg.topic() or "?"
        if err is not None:
            self.stats.failed += 1
            FAILED.labels(topic).inc()
            log.error("delivery_failed", topic=topic, error=str(err))
            return
        self.stats.delivered += 1
        DELIVERED.labels(topic).inc()
        latency = msg.latency()
        if latency is not None:
            DELIVERY_LATENCY.observe(latency)
            if time.perf_counter() - self._t0 >= self.warmup_s:
                self.stats.ack_latency_ms.append(latency * 1000.0)

    def _produce(self, topic: str, key: bytes, value: bytes, ts_ms: int) -> None:
        headers: list[tuple[str, str | bytes | None]] = [
            ("schema_version", str(SCHEMA_VERSION).encode()),
            # Wall-clock send time: the start of the end-to-end latency measurement.
            # (The record timestamp is event time, which is simulated.)
            (SENT_AT_HEADER, str(time.time_ns() // 1000).encode()),
        ]
        while True:
            try:
                self.producer.produce(
                    topic, value=value, key=key, timestamp=ts_ms, headers=headers,
                    on_delivery=self._on_delivery,
                )  # fmt: skip
                break
            except BufferError:  # local queue full: let librdkafka drain, then retry
                self.producer.poll(0.05)
        self.producer.poll(0)
        EVENTS.labels(topic).inc()
        SIM_CLOCK.set(ts_ms / 1000.0)

    def _emit(self, topic: str, key: bytes, value: bytes, ts_ms: int) -> bool:
        """Emit one event, honouring skip and limit settings. Returns False to stop."""
        if self._stop.is_set():
            return False
        produced = self.stats.transactions + self.stats.labels + self.stats.skipped
        if self.max_events is not None and produced >= self.max_events + self.skip_events:
            return False
        if self.stats.skipped < self.skip_events:
            self.stats.skipped += 1
            return True
        self.pacer.wait(ts_ms)
        self._produce(topic, key, value, ts_ms)
        if topic == TXN_RAW.name:
            self.stats.transactions += 1
        else:
            self.stats.labels += 1
        return True

    def _days(self) -> Iterator[DayRecords]:
        sim = Simulator(self.cfg)
        fmt = Formatter(sim.pop, self.cfg.seed)
        for day in sim.run():
            labels = _label_records(fmt.labels(day.labels))
            chunk: list[Record] = []
            for rec in _txn_records(fmt.transactions(day.txns)):
                chunk.append(rec)
                if len(chunk) == CHUNK:
                    yield labels, chunk
                    labels, chunk = [], []
            if chunk or labels:
                yield labels, chunk

    def run(self) -> StreamStats:
        pending_labels: list[Record] = []  # min-heap by label_ts
        t0 = self._t0 = time.perf_counter()
        keep_going = True
        try:
            source = prefetch(self._days(), self._stop) if self.prefetch else self._days()
            for labels, txns in source:
                for rec in labels:
                    heapq.heappush(pending_labels, rec)
                for ts, key, value in txns:
                    while keep_going and pending_labels and pending_labels[0][0] <= ts:
                        lts, lkey, lval = heapq.heappop(pending_labels)
                        keep_going = self._emit(TXN_LABELS.name, lkey, lval, lts)
                    keep_going = keep_going and self._emit(TXN_RAW.name, key, value, ts)
                    if not keep_going:
                        break
                if not keep_going:
                    break
            if keep_going and self.drain_labels:
                # Labels due after the simulation ends are flushed without pacing.
                self.pacer = UnpacedPacer()
                while pending_labels:
                    lts, lkey, lval = heapq.heappop(pending_labels)
                    if not self._emit(TXN_LABELS.name, lkey, lval, lts):
                        break
        finally:
            remaining = self.producer.flush(30)
            self.stats.wall_seconds = time.perf_counter() - t0
            if remaining:
                log.error("flush_incomplete", undelivered=remaining)
        log.info(
            "stream_finished",
            transactions=self.stats.transactions,
            labels=self.stats.labels,
            delivered=self.stats.delivered,
            failed=self.stats.failed,
            eps=round(self.stats.events_per_second),
        )
        return self.stats
