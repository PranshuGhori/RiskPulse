from __future__ import annotations

import uuid
from collections import defaultdict

import orjson
import pytest
from confluent_kafka import Consumer, Producer, TopicPartition

from riskpulse.config.settings import Settings
from riskpulse.infra.bootstrap import (
    bootstrap_cassandra,
    bootstrap_kafka,
    cassandra_cluster,
    check_health,
)
from riskpulse.infra.topics import ALL_TOPICS, TXN_LABELS, TXN_RAW
from riskpulse.schemas.events import LabelEvent, TransactionEvent
from riskpulse.simulator.pacing import UnpacedPacer
from riskpulse.simulator.sinks.kafka import KafkaStreamer, producer_config
from tests.helpers import tiny_config


def test_all_services_healthy(settings: Settings) -> None:
    results = {r.component: r for r in check_health(settings)}
    assert all(r.ok for r in results.values()), results
    assert "noeviction" in results["redis"].detail  # see infra/redis/redis.conf


def test_topic_bootstrap_is_idempotent(settings: Settings) -> None:
    bootstrap_kafka(settings)
    second = bootstrap_kafka(settings)
    assert second == {t.name: "exists" for t in ALL_TOPICS}


def test_cassandra_migrations_apply_once(scratch_keyspace: Settings) -> None:
    first = bootstrap_cassandra(scratch_keyspace)
    assert first == ["0001_initial.cql", "0002_label_merchant.cql", "0003_score_log.cql"]
    assert bootstrap_cassandra(scratch_keyspace) == []

    cluster = cassandra_cluster(scratch_keyspace)
    try:
        rows = cluster.connect().execute(
            "SELECT table_name FROM system_schema.tables WHERE keyspace_name = %s",
            (scratch_keyspace.cassandra.keyspace,),
        )
        tables = {r.table_name for r in rows}
        cols = cluster.connect().execute(
            "SELECT column_name FROM system_schema.columns "
            "WHERE keyspace_name = %s AND table_name = 'labels_by_txn'",
            (scratch_keyspace.cassandra.keyspace,),
        )
        label_columns = {r.column_name for r in cols}
    finally:
        cluster.shutdown()
    assert {"transactions_by_card", "score_log_by_txn", "labels_by_txn"} <= tables
    assert "merchant_id" in label_columns  # migration 0002


def _end_offsets(consumer: Consumer, topic: str, partitions: int) -> dict[int, int]:
    return {
        p: consumer.get_watermark_offsets(TopicPartition(topic, p), timeout=10)[1]
        for p in range(partitions)
    }


@pytest.mark.timeout(180)
def test_stream_to_kafka_end_to_end(settings: Settings) -> None:
    """Produce a tiny simulation, read it back, and check the contracts the downstream
    consumers rely on: valid schema, key = card_id, per-card event-time order."""
    bootstrap_kafka(settings)
    probe = Consumer(
        {"bootstrap.servers": settings.kafka.bootstrap_servers, "group.id": "rp-probe"}
    )
    start_raw = _end_offsets(probe, TXN_RAW.name, TXN_RAW.partitions)
    start_lbl = _end_offsets(probe, TXN_LABELS.name, TXN_LABELS.partitions)
    probe.close()

    producer = Producer(producer_config(settings.kafka.bootstrap_servers, "it-sim"))
    streamer = KafkaStreamer(tiny_config(days=3), producer, UnpacedPacer())
    stats = streamer.run()
    assert stats.failed == 0
    assert stats.delivered == stats.transactions + stats.labels

    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka.bootstrap_servers,
            "group.id": f"it-{uuid.uuid4().hex}",
            "enable.auto.commit": False,
        }
    )
    assignment = [TopicPartition(TXN_RAW.name, p, o) for p, o in start_raw.items()] + [
        TopicPartition(TXN_LABELS.name, p, o) for p, o in start_lbl.items()
    ]
    consumer.assign(assignment)

    seen_txn = seen_lbl = 0
    last_ts_by_card: dict[str, str] = defaultdict(str)
    partition_of_card: dict[str, int] = {}
    target = stats.transactions + stats.labels
    try:
        while seen_txn + seen_lbl < target:
            msg = consumer.poll(5.0)
            assert msg is not None, f"timed out after {seen_txn + seen_lbl}/{target} messages"
            assert msg.error() is None, msg.error()
            value = msg.value()
            assert value is not None
            if msg.topic() == TXN_RAW.name:
                evt = TransactionEvent.from_json(value)
                assert msg.key() == evt.card_id.encode()
                # Keying by card means one partition per card, so order holds per card.
                assert partition_of_card.setdefault(evt.card_id, msg.partition()) == msg.partition()
                ts = orjson.loads(value)["event_ts"]
                assert ts >= last_ts_by_card[evt.card_id]
                last_ts_by_card[evt.card_id] = ts
                seen_txn += 1
            else:
                LabelEvent.from_json(value)
                seen_lbl += 1
    finally:
        consumer.close()
    assert seen_txn == stats.transactions
    assert seen_lbl == stats.labels
