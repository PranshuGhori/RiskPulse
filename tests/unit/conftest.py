"""Fixtures shared by unit-test packages."""

from __future__ import annotations

from pathlib import Path

import pytest

from riskpulse.features.backfill import backfill
from riskpulse.simulator.sinks.parquet import generate_dataset
from tests.helpers import tiny_config


@pytest.fixture(scope="session")
def features_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 10-day tiny dataset and its reference backfill. Read-only: tests must not modify it."""
    root = tmp_path_factory.mktemp("pipeline")
    # Short label delays so a 10-day dataset has matured labels in train and validation.
    cfg = tiny_config(labels={"delay_median_days": 1.0, "min_delay_hours": 2.0})
    generate_dataset(cfg, root / "sim")
    backfill(root / "sim", root / "features")
    return root / "features"
