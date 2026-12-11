"""Declarative Kafka topic specifications and idempotent provisioning.

Topics are defined in code rather than in shell scripts, so the application, the tests and
CI all share a single definition. Provisioning can be repeated safely: missing topics are
created, existing ones are checked, and a partition-count mismatch fails loudly instead of
being "fixed". Repartitioning a keyed topic breaks per-card ordering, so it must be an
explicit migration.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from confluent_kafka.admin import AdminClient
from confluent_kafka.cimpl import NewTopic

from riskpulse.observability.logging import get_logger

log = get_logger(__name__)

DAY_MS = 24 * 60 * 60 * 1000


@dataclass(frozen=True, slots=True)
class TopicSpec:
    name: str
    partitions: int
    retention_ms: int
    key: str
    description: str
    extra_config: dict[str, str] = field(default_factory=dict)

    def config(self, replication_factor: int) -> dict[str, str]:
        cfg = {
            "retention.ms": str(self.retention_ms),
            "cleanup.policy": "delete",
            # Writes need RF-1 in-sync replicas (at least 1) to succeed with acks=all.
            "min.insync.replicas": str(max(1, replication_factor - 1)),
            "message.timestamp.type": "CreateTime",
        }
        cfg.update(self.extra_config)
        return cfg


TXN_RAW = TopicSpec("txn.raw", 12, 7 * DAY_MS, "card_id", "Authorization requests")
TXN_SCORED = TopicSpec("txn.scored", 12, 7 * DAY_MS, "txn_id", "Scores and feature snapshots")
TXN_LABELS = TopicSpec("txn.labels", 3, 30 * DAY_MS, "txn_id", "Delayed fraud labels")
TXN_DLQ = TopicSpec("txn.dlq", 1, 30 * DAY_MS, "-", "Invalid or poison messages")

ALL_TOPICS: tuple[TopicSpec, ...] = (TXN_RAW, TXN_SCORED, TXN_LABELS, TXN_DLQ)


class TopicMismatchError(RuntimeError):
    pass


def ensure_topics(
    bootstrap_servers: str,
    replication_factor: int,
    specs: tuple[TopicSpec, ...] = ALL_TOPICS,
    timeout_s: float = 30.0,
) -> dict[str, str]:
    """Create any missing topics and validate existing ones. Returns topic -> action taken."""
    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    existing = admin.list_topics(timeout=timeout_s).topics
    results: dict[str, str] = {}

    to_create = []
    for spec in specs:
        meta = existing.get(spec.name)
        if meta is None:
            to_create.append(
                NewTopic(
                    spec.name,
                    num_partitions=spec.partitions,
                    replication_factor=replication_factor,
                    config=spec.config(replication_factor),
                )
            )
            continue
        actual = len(meta.partitions)
        if actual != spec.partitions:
            raise TopicMismatchError(
                f"{spec.name}: has {actual} partitions, spec requires {spec.partitions}. "
                "Repartitioning a keyed topic breaks ordering; migrate explicitly."
            )
        results[spec.name] = "exists"

    if to_create:
        for name, fut in admin.create_topics(to_create, operation_timeout=timeout_s).items():
            fut.result(timeout=timeout_s)
            results[name] = "created"
            log.info("topic_created", topic=name)
    return results
