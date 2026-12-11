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


@pytest.fixture(scope="session", autouse=True)
def _evaluation_ledger_untouched() -> Iterator[None]:
    """Tests must never write to the real ADR-0015 evaluation ledger.

    The ledger records which test sets have been opened; a test-run entry would falsely
    mark a set as burned (this happened once, before the CLI took ``--ledger``).
    """
    from riskpulse.ml.experiment import LEDGER

    before = LEDGER.read_bytes() if LEDGER.exists() else None
    yield
    after = LEDGER.read_bytes() if LEDGER.exists() else None
    assert after == before, f"a test wrote to the real evaluation ledger {LEDGER}"
