"""commit_sync: retries what a broker restart produces, nothing else (chaos finding)."""

from __future__ import annotations

from typing import Any

import pytest
from confluent_kafka import KafkaError, KafkaException, TopicPartition

from riskpulse.online.kafka_util import commit_sync


class _Consumer:
    def __init__(self, errors: list[int]) -> None:
        self.errors, self.commits = list(errors), 0

    def commit(self, offsets: Any, asynchronous: bool) -> None:
        assert asynchronous is False
        if self.errors:
            raise KafkaException(KafkaError(self.errors.pop(0)))
        self.commits += 1


OFFSETS = [TopicPartition("t", 0, 5)]


def test_coordinator_loading_after_a_broker_restart_is_retried() -> None:
    c = _Consumer([KafkaError.COORDINATOR_LOAD_IN_PROGRESS, KafkaError.NOT_COORDINATOR])
    seen: list[str] = []
    slept: list[float] = []
    n = commit_sync(c, OFFSETS, on_retry=lambda e: seen.append(e.name()), sleep=slept.append)
    assert (n, c.commits) == (2, 1)
    assert seen == ["COORDINATOR_LOAD_IN_PROGRESS", "NOT_COORDINATOR"]
    assert slept == [0.1, 0.2]  # exponential backoff


def test_other_errors_raise_at_once() -> None:
    c = _Consumer([KafkaError.UNKNOWN_MEMBER_ID])
    with pytest.raises(KafkaException):
        commit_sync(c, OFFSETS, sleep=lambda _s: None)
    assert c.commits == 0


def test_a_coordinator_that_never_loads_raises_at_the_deadline() -> None:
    now = [0.0]

    def sleep(s: float) -> None:
        now[0] += s

    c = _Consumer([KafkaError.COORDINATOR_LOAD_IN_PROGRESS] * 1_000)
    with pytest.raises(KafkaException):
        commit_sync(c, OFFSETS, deadline_s=5.0, sleep=sleep, clock=lambda: now[0])
    assert now[0] <= 5.0
