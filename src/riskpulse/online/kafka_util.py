"""Small Kafka helpers for bounded runs (tests, benchmarks, replays)."""

from __future__ import annotations

from confluent_kafka import Consumer, TopicPartition


def end_offsets(bootstrap: str, topics: list[str]) -> list[TopicPartition]:
    """The current high-water mark of every partition of ``topics``."""
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": "riskpulse-offset-probe"})
    try:
        md = c.list_topics(timeout=10)
        out = []
        for t in topics:
            for p in sorted(md.topics[t].partitions):
                _, high = c.get_watermark_offsets(TopicPartition(t, p), timeout=10)
                out.append(TopicPartition(t, p, high))
        return out
    finally:
        c.close()


def start_group_at(bootstrap: str, group: str, offsets: list[TopicPartition]) -> None:
    """Commit ``offsets`` for ``group`` so its members start exactly there.

    Starting a fresh group at the current end with ``auto.offset.reset=latest`` races with
    the group's first rebalance (events produced meanwhile are skipped). Committing the
    start positions first makes a bounded run deterministic.
    """
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": group, "enable.auto.commit": False})
    try:
        c.commit(offsets=offsets, asynchronous=False)
    finally:
        c.close()
