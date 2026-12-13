"""Small Kafka helpers: a commit that survives a broker restart, and helpers for bounded
runs (tests, benchmarks, replays)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from confluent_kafka import Consumer, KafkaError, KafkaException, TopicPartition

# Commit errors a broker restart or a coordinator move produces. The commit succeeds once the
# group coordinator has loaded, usually within seconds. librdkafka does not mark these
# retriable on a synchronous commit's exception, so they are listed.
RETRIABLE_COMMIT_ERRORS = frozenset({
    KafkaError.COORDINATOR_LOAD_IN_PROGRESS, KafkaError.COORDINATOR_NOT_AVAILABLE,
    KafkaError.NOT_COORDINATOR, KafkaError.REQUEST_TIMED_OUT, KafkaError.NETWORK_EXCEPTION,
    KafkaError._TIMED_OUT, KafkaError._TRANSPORT, KafkaError._WAIT_COORD,
})  # fmt: skip


def commit_sync(
    consumer: Any,
    offsets: list[TopicPartition],
    *,
    deadline_s: float = 30.0,
    on_retry: Callable[[KafkaError], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Commit ``offsets`` synchronously, retrying the transient errors above.

    Returns the number of retries. Any other error, or the deadline passing, raises. The
    caller has not committed, so the batch is redelivered, which is idempotent (ADR-0006,
    ADR-0032). Found by the chaos suite: after a broker restart both scorers exited on
    ``COORDINATOR_LOAD_IN_PROGRESS``.
    """
    end = clock() + deadline_s
    backoff, retries = 0.1, 0
    while True:
        try:
            consumer.commit(offsets=offsets, asynchronous=False)
            return retries
        except KafkaException as exc:
            err = exc.args[0] if exc.args else None
            if not isinstance(err, KafkaError):
                raise
            transient = err.code() in RETRIABLE_COMMIT_ERRORS or err.retriable()
            if not transient or clock() + backoff > end:
                raise
            if on_retry is not None:
                on_retry(err)
            retries += 1
            sleep(backoff)
            backoff = min(backoff * 2, 2.0)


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
