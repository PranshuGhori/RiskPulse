from __future__ import annotations

from collections.abc import Iterator

import pytest

from riskpulse.config.settings import get_settings
from tests.helpers import SimRun, tiny_config


@pytest.fixture(scope="session")
def tiny_run() -> SimRun:
    """One deterministic tiny simulation, shared by all read-only tests."""
    return SimRun(tiny_config())


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
