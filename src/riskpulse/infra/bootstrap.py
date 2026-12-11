"""Bring infrastructure to the state the application expects, and check its health.

Every step is idempotent, so ``riskpulse infra bootstrap`` is safe to run on every deploy.
"""

from __future__ import annotations

from dataclasses import dataclass

import redis
from cassandra import ConsistencyLevel
from cassandra.cluster import EXEC_PROFILE_DEFAULT, Cluster, ExecutionProfile
from cassandra.policies import DCAwareRoundRobinPolicy, TokenAwarePolicy
from confluent_kafka.admin import AdminClient

from riskpulse.config.settings import Settings
from riskpulse.infra.topics import ensure_topics
from riskpulse.storage.migrations import apply_migrations


@dataclass(frozen=True, slots=True)
class HealthResult:
    component: str
    ok: bool
    detail: str


def cassandra_cluster(settings: Settings) -> Cluster:
    """A ``Cluster`` with token-aware, DC-local routing.

    Token awareness sends each request straight to a replica that owns the partition,
    saving a coordinator hop. DC-local routing keeps traffic out of remote datacentres.
    """
    c = settings.cassandra
    profile = ExecutionProfile(
        load_balancing_policy=TokenAwarePolicy(DCAwareRoundRobinPolicy(local_dc=c.local_dc)),
        consistency_level=ConsistencyLevel.name_to_value[c.consistency],
        request_timeout=c.request_timeout_s,
    )
    return Cluster(
        contact_points=c.contact_points,
        port=c.port,
        execution_profiles={EXEC_PROFILE_DEFAULT: profile},
        protocol_version=5,
        connect_timeout=c.connect_timeout_s,
    )


def bootstrap_kafka(settings: Settings) -> dict[str, str]:
    return ensure_topics(settings.kafka.bootstrap_servers, settings.kafka.replication_factor)


def bootstrap_cassandra(settings: Settings) -> list[str]:
    cluster = cassandra_cluster(settings)
    try:
        session = cluster.connect()
        c = settings.cassandra
        return apply_migrations(session, c.keyspace, c.replication_factor, c.local_dc)
    finally:
        cluster.shutdown()


def check_health(settings: Settings) -> list[HealthResult]:
    results: list[HealthResult] = []

    try:
        md = AdminClient({"bootstrap.servers": settings.kafka.bootstrap_servers}).list_topics(
            timeout=5
        )
        results.append(HealthResult("kafka", True, f"{len(md.brokers)} broker(s)"))
    except Exception as exc:  # noqa: BLE001 - health checks report, never raise
        results.append(HealthResult("kafka", False, str(exc)))

    try:
        client = redis.Redis.from_url(settings.redis.url, socket_timeout=2)
        policy = client.config_get("maxmemory-policy").get("maxmemory-policy", "?")
        client.ping()
        results.append(HealthResult("redis", True, f"maxmemory-policy={policy}"))
    except Exception as exc:  # noqa: BLE001
        results.append(HealthResult("redis", False, str(exc)))

    cluster = cassandra_cluster(settings)
    try:
        row = cluster.connect().execute("SELECT release_version FROM system.local").one()
        results.append(HealthResult("cassandra", True, f"release {row.release_version}"))
    except Exception as exc:  # noqa: BLE001
        results.append(HealthResult("cassandra", False, str(exc)))
    finally:
        cluster.shutdown()

    return results
