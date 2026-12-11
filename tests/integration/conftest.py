"""Integration tests run against a live ``core`` stack.

Locally they are skipped unless ``RISKPULSE_INTEGRATION=1``. CI sets it, and there a missing
service is a failure, never a silent skip.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest

from riskpulse.config.settings import Settings

ENABLED = os.environ.get("RISKPULSE_INTEGRATION") == "1"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if "tests/integration" in str(item.path):
            item.add_marker(pytest.mark.integration)
            if not ENABLED:
                item.add_marker(pytest.mark.skip(reason="set RISKPULSE_INTEGRATION=1"))


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def scratch_keyspace(settings: Settings) -> Iterator[Settings]:
    """A throwaway keyspace so migration tests never touch the real one."""
    name = f"rp_test_{uuid.uuid4().hex[:10]}"
    scoped = settings.model_copy(
        update={"cassandra": settings.cassandra.model_copy(update={"keyspace": name})}
    )
    yield scoped
    from riskpulse.infra.bootstrap import cassandra_cluster  # noqa: PLC0415

    cluster = cassandra_cluster(settings)
    try:
        cluster.connect().execute(f"DROP KEYSPACE IF EXISTS {name}")
    finally:
        cluster.shutdown()
