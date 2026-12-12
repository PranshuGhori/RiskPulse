"""Persistence writer against live Kafka + Cassandra: idempotent upserts, all three topics."""

from __future__ import annotations

import uuid

import orjson
from confluent_kafka import Producer

from riskpulse.config.settings import Settings
from riskpulse.features.spec import N_FEATURES
from riskpulse.infra.bootstrap import bootstrap_cassandra, cassandra_cluster
from riskpulse.infra.topics import TXN_LABELS, TXN_RAW, TXN_SCORED
from riskpulse.online.kafka_util import end_offsets, start_group_at
from riskpulse.online.persist import PersistenceWriter
from riskpulse.simulator.sinks.kafka import _label_records, _txn_records, producer_config
from tests.helpers import SimRun, tiny_config


def _scored(txn: dict[str, object]) -> bytes:
    return orjson.dumps(
        {
            "schema_version": 1, "event_type": "scored", "txn_id": txn["txn_id"],
            "card_id": txn["card_id"], "event_ts": txn["event_ts"],
            "scored_at": "2026-12-11T00:00:00.000Z", "score": 0.5, "decision": "review",
            "model_version": "m1", "feature_spec_version": "2-test", "features": [0.0] * N_FEATURES,
            "degraded": False, "latency_us": 10,
        }
    )  # fmt: skip


def test_writer_upserts_every_topic_idempotently(scratch_keyspace: Settings) -> None:
    s = scratch_keyspace
    bootstrap_cassandra(s)
    group = f"it-persist-{uuid.uuid4().hex[:8]}"
    topics = [TXN_RAW.name, TXN_SCORED.name, TXN_LABELS.name]
    start_group_at(s.kafka.bootstrap_servers, group, end_offsets(s.kafka.bootstrap_servers, topics))

    run = SimRun(tiny_config(days=1))
    txns = list(_txn_records(run.transactions.slice(0, 300)))
    labels = _label_records(run.labels)[:20]
    p = Producer(producer_config(s.kafka.bootstrap_servers, "it-persist"))
    for _ in range(2):  # every message twice: redelivery must not create duplicates
        for _, key, value in txns:
            p.produce(TXN_RAW.name, key=key, value=value)
            body = orjson.loads(value)
            p.produce(TXN_SCORED.name, key=body["txn_id"].encode(), value=_scored(body))
        for _, key, value in labels:
            p.produce(TXN_LABELS.name, key=key, value=value)
    assert p.flush(30) == 0

    written = PersistenceWriter(s, group=group, idle_exit_s=3.0).run()
    assert written == 2 * (2 * len(txns) + len(labels))

    cluster = cassandra_cluster(s)
    try:
        db = cluster.connect(s.cassandra.keyspace)
        ids = [uuid.UUID(orjson.loads(v)["txn_id"]) for _, _, v in txns]
        n_scores = sum(
            1
            for i in ids
            if db.execute("SELECT txn_id FROM scores_by_txn WHERE txn_id=%s", (i,)).one()
        )
        assert n_scores == len(txns)
        card = orjson.loads(txns[0][2])["card_id"]
        month = orjson.loads(txns[0][2])["event_ts"][:7]
        rows = list(db.execute(
            "SELECT txn_id FROM transactions_by_card WHERE card_id=%s AND month=%s", (card, month)
        ))  # fmt: skip
        expected = sum(
            1 for _, _, v in txns
            if orjson.loads(v)["card_id"] == card and orjson.loads(v)["event_ts"][:7] == month
        )  # fmt: skip
        assert len(rows) == expected  # upserts: twice-delivered rows are stored once
        if labels:
            lab = orjson.loads(labels[0][2])
            row = db.execute(
                "SELECT merchant_id, is_fraud FROM labels_by_txn WHERE txn_id=%s",
                (uuid.UUID(lab["txn_id"]),),
            ).one()
            assert row.merchant_id == lab["merchant_id"]
            assert row.is_fraud is True
    finally:
        cluster.shutdown()
