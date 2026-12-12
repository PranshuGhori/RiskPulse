"""Distributed feature backfill on Spark (ADR-0023).

Runs the entity-partitioned plan of :mod:`riskpulse.features.partitioned`:

1. group transactions by card, by merchant (cogrouped with that merchant's labels), by
   device and by IP;
2. replay each group with the reference engine (``applyInPandas``);
3. join the four column sets on ``txn_id`` and attach the supervision columns;
4. stage the result partitioned by day. A single-process step then writes
   ``features.parquet`` in canonical order, with the reference backfill's schema and one
   row group per day.

The output is meant to be **bit-identical** to :func:`riskpulse.features.backfill.backfill`.
:func:`compare_backfills` checks that on every row and column. Spark distributes the work,
but no feature logic lives here. Spark needs a JRE (17 or 21): ``make spark-image`` builds
one, and CI uses ``actions/setup-java``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from riskpulse.features.backfill import (
    DAY_MS,
    FEATURES_FILE,
    MANIFEST_FILE,
    META_SCHEMA,
    OUTPUT_SCHEMA,
    refuse_other_spec,
)
from riskpulse.features.partitioned import (
    CARD_COLS,
    DEVICE_COLS,
    IP_COLS,
    MERCHANT_COLS,
    card_group,
    device_group,
    ip_group,
    merchant_group,
)
from riskpulse.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from riskpulse.simulator.sinks.parquet import load_manifest

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

STAGING = "_spark_staging"


def _schema(cols: tuple[str, ...]) -> str:
    return ", ".join(["txn_id string", *(f"`{c}` float" for c in cols)])


# Module-level so Spark pickles a reference, not a closure.
def _card(pdf: pd.DataFrame) -> pd.DataFrame:
    return card_group(pdf)


def _merchant(txns: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    if txns.empty:  # labels whose merchant never transacted in the dataset
        return pd.DataFrame({"txn_id": pd.Series(dtype=object)} | {c: [] for c in MERCHANT_COLS})
    return merchant_group(txns, labels)


def _device(pdf: pd.DataFrame) -> pd.DataFrame:
    return device_group(pdf)


def _ip(pdf: pd.DataFrame) -> pd.DataFrame:
    return ip_group(pdf)


def session(master: str = "local[*]", driver_memory: str = "2g") -> SparkSession:
    from pyspark.sql import SparkSession  # noqa: PLC0415 -- optional extra

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    cores = os.cpu_count() or 4
    return (
        SparkSession.builder.master(master)
        .appName("riskpulse-backfill")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.shuffle.partitions", str(4 * cores))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def _inputs(spark: SparkSession, dataset: Path) -> tuple[DataFrame, DataFrame, DataFrame]:
    from pyspark.sql import functions as F  # noqa: N812, PLC0415

    txns = spark.read.parquet(str(dataset / "transactions")).select(
        "txn_id",
        F.unix_millis("event_ts").alias("ts"),
        "card_id",
        "merchant_id",
        F.col("mcc").cast("int").alias("mcc"),
        "amount_cents",
        (F.col("channel") == "ecom").alias("ecom"),
        "lat",
        "lon",
        "issuer_country",
        "merchant_country",
        "device_id",
        "ip_address",
    )
    labels = spark.read.parquet(str(dataset / "labels")).select(
        "txn_id", F.unix_millis("label_ts").alias("label_ts"), "card_id", "merchant_id"
    )
    truth = (
        spark.read.parquet(str(dataset / "ground_truth"))
        .where(F.col("is_true_fraud"))
        .select("txn_id", "fraud_type")
    )
    return txns, labels, truth


def _require_unique(df: DataFrame, what: str) -> int:
    from pyspark.sql import functions as F  # noqa: N812, PLC0415

    row = df.agg(F.count("*").alias("n"), F.countDistinct("txn_id").alias("d")).first()
    if row is None or row["n"] != row["d"]:
        # The reference replays duplicates in order; a join on txn_id cannot. Refuse rather
        # than silently produce something else.
        dupes = row["n"] - row["d"] if row is not None else "?"
        raise ValueError(f"{what}: {dupes} duplicate txn_id values")
    return int(row["n"])


def spark_backfill(
    dataset: Path,
    out_dir: Path,
    *,
    master: str = "local[*]",
    driver_memory: str = "2g",
) -> dict[str, Any]:
    """Write ``features.parquet`` and its manifest, as :func:`backfill` does; return it."""
    from pyspark.sql import functions as F  # noqa: N812, PLC0415

    src = load_manifest(dataset)
    start_ms = int(
        datetime.fromisoformat(src["config"]["start_date"]).replace(tzinfo=UTC).timestamp() * 1000
    )
    refuse_other_spec(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = out_dir / STAGING
    if staging.exists():
        shutil.rmtree(staging)  # a previous run's partial output; never the published file
    wall0 = time.perf_counter()
    spark = session(master, driver_memory)
    try:
        txns, labels, truth = _inputs(spark, dataset)
        n = _require_unique(txns, "transactions")
        _require_unique(truth, "ground truth (fraud rows)")

        card = txns.groupBy("card_id").applyInPandas(_card, _schema(CARD_COLS))
        merchant = (
            txns.groupBy("merchant_id")
            .cogroup(labels.groupBy("merchant_id"))
            .applyInPandas(_merchant, _schema(MERCHANT_COLS))
        )
        device = (
            txns.where(F.col("device_id").isNotNull())
            .groupBy("device_id")
            .applyInPandas(_device, _schema(DEVICE_COLS))
        )
        ip = (
            txns.where(F.col("ip_address").isNotNull())
            .groupBy("ip_address")
            .applyInPandas(_ip, _schema(IP_COLS))
        )
        meta = txns.select(
            "txn_id",
            "card_id",
            "merchant_id",
            F.col("ts").alias("event_ts_ms"),
            F.expr(f"(ts - {start_ms}) div {DAY_MS}").cast("short").alias("day"),
            "amount_cents",
        )
        first_label = labels.groupBy("txn_id").agg(F.min("label_ts").alias("label_ts_ms"))
        fraud = truth.withColumn("is_true_fraud", F.lit(True))
        out = (
            meta.join(card, "txn_id")
            .join(merchant, "txn_id")
            .join(device, "txn_id", "left")
            .join(ip, "txn_id", "left")
            .join(first_label, "txn_id", "left")
            .join(fraud, "txn_id", "left")
            .fillna(0.0, subset=[*DEVICE_COLS, *IP_COLS])  # no device or IP: 0 (spec)
            .fillna(False, subset=["is_true_fraud"])
            .select(*(name for name, _ in META_SCHEMA), *FEATURE_NAMES)
        )
        out.write.partitionBy("day").parquet(str(staging))
        spark_version = spark.version
    finally:
        spark.stop()

    rows = _publish(staging, out_dir)
    if rows != n:
        raise RuntimeError(f"staged {rows} rows for {n} transactions")
    shutil.rmtree(staging)
    wall = time.perf_counter() - wall0
    manifest = {
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "features": list(FEATURE_NAMES),
        "dataset": src["dataset"],
        "dataset_fingerprint": src["fingerprint"],
        "rows": rows,
        "wall_seconds": round(wall, 2),
        "backfill_engine": "spark",
        "spark": {"version": spark_version, "master": master, "driver_memory": driver_memory},
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _publish(staging: Path, out_dir: Path) -> int:
    """Write staged day partitions as ``features.parquet``: canonical order, reference schema."""
    days = sorted((int(p.name.split("=", 1)[1]), p) for p in staging.glob("day=*") if p.is_dir())
    tmp = out_dir / (FEATURES_FILE + ".tmp")
    rows = 0
    with pq.ParquetWriter(tmp, OUTPUT_SCHEMA, compression="zstd") as w:
        for day, path in days:
            t = pq.read_table(path)
            t = t.append_column("day", pa.array(np.full(t.num_rows, day, np.int16), pa.int16()))
            t = t.sort_by([("event_ts_ms", "ascending"), ("txn_id", "ascending")])
            t = t.select(OUTPUT_SCHEMA.names).cast(OUTPUT_SCHEMA)
            w.write_table(t)
            rows += t.num_rows
    tmp.replace(out_dir / FEATURES_FILE)
    return rows


def _differing(a: pa.ChunkedArray, b: pa.ChunkedArray) -> int:
    """Rows where two columns differ; two nulls are equal, a null and a value are not."""
    both_null = pc.and_(pc.is_null(a), pc.is_null(b))
    equal = pc.fill_null(pc.equal(a, b), False)
    return int(pc.sum(pc.invert(pc.or_(equal, both_null))).as_py() or 0)


def compare_backfills(a: Path, b: Path) -> dict[str, Any]:
    """Row-by-row, bitwise comparison of two backfills' ``features.parquet``.

    Identical means the same rows in the same order, equal metadata and supervision
    columns, and every float32 feature equal bit for bit. The files are compared one day
    at a time (each is sorted by day), so memory is bounded by a day of each, not by the
    dataset.
    """
    fa, fb = pq.ParquetFile(a / FEATURES_FILE), pq.ParquetFile(b / FEATURES_FILE)
    rows = [fa.metadata.num_rows, fb.metadata.num_rows]
    out: dict[str, Any] = {"rows": rows, "columns": {}}
    if rows[0] != rows[1] or not fa.schema_arrow.equals(fb.schema_arrow):
        out["identical"] = False
        out["reason"] = "row count or schema differs"
        return out
    days_a = pq.read_table(a / FEATURES_FILE, columns=["day"]).column("day")
    days_b = pq.read_table(b / FEATURES_FILE, columns=["day"]).column("day")
    if not days_a.equals(days_b):
        out["identical"] = False
        out["reason"] = "rows are not in the same day order"
        return out
    cols: dict[str, dict[str, Any]] = {
        n: {"rows_differing": 0, **({"max_abs_diff": 0.0} if n in FEATURE_NAMES else {})}
        for n in fa.schema_arrow.names
    }
    for day in pc.unique(days_a).to_pylist():
        ta = pq.read_table(a / FEATURES_FILE, filters=[("day", "=", day)])
        tb = pq.read_table(b / FEATURES_FILE, filters=[("day", "=", day)])
        for name in fa.schema_arrow.names:
            ca, cb = ta.column(name), tb.column(name)
            if name in FEATURE_NAMES:
                xa, xb = ca.to_numpy(), cb.to_numpy()
                diff = int(np.count_nonzero(xa.view(np.uint32) != xb.view(np.uint32)))
                if diff:
                    gap = float(np.max(np.abs(xa.astype(np.float64) - xb.astype(np.float64))))
                    cols[name]["max_abs_diff"] = max(cols[name]["max_abs_diff"], gap)
            else:
                diff = 0 if ca.equals(cb) else _differing(ca, cb)
            cols[name]["rows_differing"] += diff
    out["columns"] = cols
    out["identical"] = all(c["rows_differing"] == 0 for c in cols.values())
    return out
