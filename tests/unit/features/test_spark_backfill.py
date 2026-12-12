"""The Spark backfill (ADR-0023) against the reference, bit for bit. Needs a JRE."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest


def _java_works() -> bool:
    java = shutil.which("java")
    if java is None:
        return False
    try:  # macOS ships a /usr/bin/java stub that fails when no JDK is installed
        done = subprocess.run([java, "-version"], check=False, capture_output=True, timeout=30)  # noqa: S603
        return done.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = [
    pytest.mark.spark,
    # PySpark 4.3 warns that pandas 3 is not yet fully supported. The project pins one pandas
    # (3.x); this test's bitwise comparison is the guard that the pandas path is exact.
    pytest.mark.filterwarnings("ignore:PySpark does not yet fully support pandas:FutureWarning"),
    pytest.mark.skipif(importlib.util.find_spec("pyspark") is None, reason="spark extra"),
    pytest.mark.skipif(not _java_works(), reason="no Java runtime; `make spark-test` uses Docker"),
]


def test_spark_backfill_is_bit_identical_to_the_reference(
    features_dir: Path, tmp_path: Path
) -> None:
    from riskpulse.features.backfill import load_features_manifest
    from riskpulse.features.spark_backfill import compare_backfills, spark_backfill

    out = tmp_path / "spark"
    man = spark_backfill(features_dir.parent / "sim", out, master="local[2]", driver_memory="1g")
    ref = load_features_manifest(features_dir)
    assert man["rows"] == ref["rows"]
    assert man["feature_spec_version"] == ref["feature_spec_version"]
    assert man["dataset_fingerprint"] == ref["dataset_fingerprint"]
    r = compare_backfills(features_dir, out)
    bad = {k: v for k, v in r["columns"].items() if v["rows_differing"]}
    assert r["identical"], bad
    assert not (out / "_spark_staging").exists()
