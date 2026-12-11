"""Persistence writer: ``txn.raw`` / ``txn.scored`` / ``txn.labels`` → Cassandra.

Off the scoring path (ARCHITECTURE §10). Every write is an idempotent upsert keyed by
``txn_id`` (ADR-0006), prepared once and executed concurrently. Offsets are committed only
after a batch's writes have all succeeded; on error the batch is retried with backoff and
consumption pauses meanwhile, which is the backpressure: Kafka holds the data (7-day
retention) until Cassandra recovers.
"""

from __future__ import annotations

import signal
import time
import zlib
from datetime import UTC, datetime
from types import FrameType
from typing import Any
from uuid import UUID

from cassandra.concurrent import execute_concurrent_with_args
from cassandra.query import PreparedStatement
from confluent_kafka import Consumer, Message, TopicPartition
from pydantic import ValidationError

from riskpulse.config.settings import Settings
from riskpulse.infra.bootstrap import cassandra_cluster
from riskpulse.infra.topics import TXN_LABELS, TXN_RAW, TXN_SCORED
from riskpulse.observability.logging import get_logger
from riskpulse.online import metrics as m
from riskpulse.online.scoring import consumer_config
from riskpulse.schemas.events import LabelEvent, ScoredTransaction, TransactionEvent

log = get_logger(__name__)

DAY_BUCKETS = 16

INSERTS = {
    "transactions_by_card": (
        "INSERT INTO transactions_by_card (card_id, month, event_ts, txn_id, customer_id, "
        "merchant_id, mcc, amount_cents, currency, channel, lat, lon, issuer_country, "
        "merchant_country, device_id, ip_address) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
    ),
    "transactions_by_day": (
        "INSERT INTO transactions_by_day (day, bucket, event_ts, txn_id, payload) "
        "VALUES (?,?,?,?,?)"
    ),
    "scores_by_txn": (
        "INSERT INTO scores_by_txn (txn_id, card_id, event_ts, scored_at, score, decision, "
        "model_version, feature_spec_version, features, degraded, latency_us) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)"
    ),
    "labels_by_txn": (
        "INSERT INTO labels_by_txn (txn_id, card_id, is_fraud, source, label_ts, merchant_id) "
        "VALUES (?,?,?,?,?,?)"
    ),
}


def rows_for(topic: str, value: bytes) -> list[tuple[str, tuple[Any, ...]]]:
    """Map one message to (table, bound values) rows. Raises ValidationError if invalid."""
    if topic == TXN_RAW.name:
        e = TransactionEvent.model_validate_json(value)
        tid = UUID(e.txn_id)
        ts = e.event_ts.astimezone(UTC)
        return [
            ("transactions_by_card", (
                e.card_id, ts.strftime("%Y-%m"), ts, tid, e.customer_id, e.merchant_id,
                e.mcc, e.amount_cents, e.currency, e.channel.value, e.lat, e.lon,
                e.issuer_country, e.merchant_country, e.device_id, e.ip_address,
            )),
            ("transactions_by_day", (
                ts.date(), zlib.crc32(tid.bytes) % DAY_BUCKETS, ts, tid, value,
            )),
        ]  # fmt: skip
    if topic == TXN_SCORED.name:
        s = ScoredTransaction.model_validate_json(value)
        return [
            ("scores_by_txn", (
                UUID(s.txn_id), s.card_id, s.event_ts, s.scored_at, s.score, s.decision.value,
                s.model_version, s.feature_spec_version, s.features, s.degraded, s.latency_us,
            ))
        ]  # fmt: skip
    if topic == TXN_LABELS.name:
        lab = LabelEvent.model_validate_json(value)
        return [
            ("labels_by_txn", (
                UUID(lab.txn_id), lab.card_id, lab.is_fraud, lab.source, lab.label_ts,
                lab.merchant_id,
            ))
        ]  # fmt: skip
    raise ValueError(f"unexpected topic {topic}")


class PersistenceWriter:
    def __init__(
        self,
        settings: Settings,
        *,
        group: str = "riskpulse-persist",
        batch_max: int = 2_000,
        concurrency: int = 64,
        offset_reset: str = "earliest",
        idle_exit_s: float | None = None,
    ) -> None:
        self.cluster = cassandra_cluster(settings)
        self.session = self.cluster.connect(settings.cassandra.keyspace)
        self.prepared: dict[str, PreparedStatement] = {
            t: self.session.prepare(q) for t, q in INSERTS.items()
        }
        self.consumer = Consumer(
            consumer_config(settings.kafka.bootstrap_servers, group, offset_reset)
        )
        self.batch_max, self.concurrency, self.idle_exit_s = batch_max, concurrency, idle_exit_s
        self.written = 0
        self._stop = False

    def install_signal_handlers(self) -> None:
        def _h(signum: int, _f: FrameType | None) -> None:
            log.info("shutdown_requested", signal=signum)
            self._stop = True

        signal.signal(signal.SIGTERM, _h)
        signal.signal(signal.SIGINT, _h)

    def write(self, msgs: list[Message]) -> None:
        by_table: dict[str, list[tuple[Any, ...]]] = {}
        for msg in msgs:
            if msg.error():
                continue
            try:
                for table, row in rows_for(msg.topic() or "", msg.value() or b""):
                    by_table.setdefault(table, []).append(row)
            except (ValidationError, ValueError):
                m.PERSIST_INVALID.inc()  # the scorer dead-letters invalid transactions
        t = time.perf_counter()
        backoff = 0.2
        while True:
            try:
                for table, rows in by_table.items():
                    results = execute_concurrent_with_args(
                        self.session, self.prepared[table], rows,
                        concurrency=self.concurrency, raise_on_first_error=True,
                    )  # fmt: skip
                    if not all(ok for ok, _ in results):  # pragma: no cover - raised above
                        raise RuntimeError("write failed")
                break
            except Exception as exc:
                m.PERSIST_RETRIES.inc()
                log.warning("persist_retry", error=type(exc).__name__, backoff_s=backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
                if self._stop:
                    raise
        for table, rows in by_table.items():
            m.PERSIST_ROWS.labels(table).inc(len(rows))
        m.PERSIST_BATCH.observe(time.perf_counter() - t)
        offsets: dict[tuple[str, int], int] = {}
        for msg in msgs:
            if msg.error() is None:
                k = (msg.topic() or "", msg.partition() or 0)
                offsets[k] = max(offsets.get(k, -1), (msg.offset() or 0) + 1)
        self.consumer.commit(
            offsets=[TopicPartition(tp, p, o) for (tp, p), o in offsets.items()],
            asynchronous=False,
        )
        self.written += len(msgs)

    def run(self) -> int:
        self.consumer.subscribe([TXN_RAW.name, TXN_SCORED.name, TXN_LABELS.name])
        last = time.monotonic()
        while not self._stop:
            msgs = self.consumer.consume(self.batch_max, 0.1)
            if msgs:
                self.write(msgs)
                last = time.monotonic()
            elif self.idle_exit_s and time.monotonic() - last > self.idle_exit_s:
                break
        self.consumer.close()
        self.cluster.shutdown()
        log.info("persist_stopped", written=self.written, at=datetime.now(UTC).isoformat())
        return self.written
