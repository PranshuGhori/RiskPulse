"""Offline feature backfill: replay a simulator dataset through the reference engine.

Point-in-time correctness comes from replay, not from joins. Transactions and labels are
merged into one stream in canonical order and fed to :class:`FeatureEngine`, which emits
each transaction's features from the state *before* that transaction is applied. That is
the same computation the online scorer performs (ADR-0009). The usual source of training/
serving skew, an "as-of join" written separately from the online code, does not exist.

Ordering
--------
* Transactions: ``(event_ts, txn_id)``. Each day's file is already in event-time order;
  re-sorting with the tie-breaker makes the order total and reproducible.
* Labels: by ``(label_ts, txn_id)``. A label is fed to the engine before any transaction
  with ``event_ts >= label_ts``. The engine then holds it back by the T2 staleness lag.

Outputs
-------
``features.parquet`` has one row per transaction in canonical order. It holds identifiers,
supervision columns and the feature vector. Supervision columns are *never* inputs:

* ``label_ts``: when the chargeback/report arrived (null if never reported). Training sets
  are built "as of" a cutoff by filtering on it (see :mod:`riskpulse.ml.splits`).
* ``is_true_fraud`` / ``fraud_type``: simulator ground truth, for evaluation only.

The engine is single-threaded Python. Replay speed is reported in the manifest as a
*component* figure (ADR-0014). The streaming T2 job (Spark, Phase 3) is parity-tested
against this engine rather than reimplementing the specification.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from riskpulse.features.engine import FeatureEngine, LabelIn, TxnIn
from riskpulse.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION, PARAMS, FeatureParams
from riskpulse.simulator.sinks.parquet import load_manifest

DAY_MS = 86_400_000
FEATURES_FILE = "features.parquet"
MANIFEST_FILE = "features_manifest.json"

META_SCHEMA = [
    ("txn_id", pa.string()),
    ("card_id", pa.string()),
    ("merchant_id", pa.string()),
    ("event_ts_ms", pa.int64()),
    ("day", pa.int16()),
    ("amount_cents", pa.int64()),
    ("is_true_fraud", pa.bool_()),
    ("fraud_type", pa.string()),
    ("label_ts_ms", pa.int64()),
]
OUTPUT_SCHEMA = pa.schema(
    [pa.field(n, t) for n, t in META_SCHEMA]
    + [pa.field(n, pa.float32(), nullable=False) for n in FEATURE_NAMES]
)


def _partitions(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("date=*") if p.is_dir())


def _read_dir(root: Path) -> pa.Table:
    parts = [pq.read_table(p / "part-0.parquet") for p in _partitions(root)]
    return pa.concat_tables(parts) if parts else pa.table({})


def _epoch_ms(col: pa.ChunkedArray) -> pa.Array:
    return pc.cast(col, pa.int64())


def load_labels(dataset: Path) -> list[LabelIn]:
    """All reported labels in canonical label order."""
    t = _read_dir(dataset / "labels")
    if t.num_rows == 0:
        return []
    t = t.sort_by([("label_ts", "ascending"), ("txn_id", "ascending")])
    ts = _epoch_ms(t.column("label_ts")).to_pylist()
    tid = t.column("txn_id").to_pylist()
    card = t.column("card_id").to_pylist()
    merch = t.column("merchant_id").to_pylist()
    return [LabelIn(tid[i], ts[i], card[i], merch[i]) for i in range(t.num_rows)]


def _supervision(dataset: Path) -> tuple[dict[str, int], dict[str, str]]:
    """txn_id -> first label_ts, and txn_id -> fraud_type (true fraud only)."""
    labels = _read_dir(dataset / "labels")
    label_ts: dict[str, int] = {}
    if labels.num_rows:
        for tid, ts in zip(
            labels.column("txn_id").to_pylist(),
            _epoch_ms(labels.column("label_ts")).to_pylist(),
            strict=True,
        ):
            label_ts[tid] = min(ts, label_ts.get(tid, ts))
    truth = _read_dir(dataset / "ground_truth")
    ftype: dict[str, str] = {}
    if truth.num_rows:
        mask = truth.column("is_true_fraud")
        t = truth.filter(mask)
        ftype = dict(
            zip(t.column("txn_id").to_pylist(), t.column("fraud_type").to_pylist(), strict=True)
        )
    return label_ts, ftype


def _day_transactions(path: Path) -> pa.Table:
    t = pq.read_table(path / "part-0.parquet")
    return t.sort_by([("event_ts", "ascending"), ("txn_id", "ascending")])


def iter_feature_batches(
    dataset: Path, params: FeatureParams = PARAMS
) -> Iterator[tuple[pa.RecordBatch, int]]:
    """Yield one record batch of features per day, plus engine time in nanoseconds."""
    manifest = load_manifest(dataset)
    start_ms = int(
        datetime.fromisoformat(manifest["config"]["start_date"]).replace(tzinfo=UTC).timestamp()
        * 1000
    )
    labels = load_labels(dataset)
    label_ts, ftype = _supervision(dataset)
    # The backfill source holds no duplicate deliveries, so the dedupe store (a 24 h map
    # of feature vectors) would only cost memory. Replay safety is tested separately.
    engine = FeatureEngine(params, dedupe_ttl_ms=None)
    li = 0
    n_labels = len(labels)

    for part in _partitions(dataset / "transactions"):
        t = _day_transactions(part)
        n = t.num_rows
        ts = _epoch_ms(t.column("event_ts")).to_pylist()
        tid = t.column("txn_id").to_pylist()
        card = t.column("card_id").to_pylist()
        merch = t.column("merchant_id").to_pylist()
        mcc = t.column("mcc").to_pylist()
        amt = t.column("amount_cents").to_pylist()
        ecom = [c == "ecom" for c in t.column("channel").to_pylist()]
        lat = t.column("lat").to_pylist()
        lon = t.column("lon").to_pylist()
        icty = t.column("issuer_country").to_pylist()
        mcty = t.column("merchant_country").to_pylist()
        dev = t.column("device_id").to_pylist()
        ip = t.column("ip_address").to_pylist()

        out = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
        t0 = time.perf_counter_ns()
        for i in range(n):
            now = ts[i]
            while li < n_labels and labels[li].ts <= now:
                engine.on_label(labels[li])
                li += 1
            out[i] = engine.on_transaction(
                TxnIn(
                    tid[i],
                    now,
                    card[i],
                    merch[i],
                    mcc[i],
                    amt[i],
                    ecom[i],
                    lat[i],
                    lon[i],
                    icty[i],
                    mcty[i],
                    dev[i],
                    ip[i],
                )
            )
        elapsed = time.perf_counter_ns() - t0

        ts_np = np.asarray(ts, dtype=np.int64)
        meta: list[pa.Array] = [
            pa.array(tid, pa.string()),
            pa.array(card, pa.string()),
            pa.array(merch, pa.string()),
            pa.array(ts_np, pa.int64()),
            pa.array(((ts_np - start_ms) // DAY_MS).astype(np.int16), pa.int16()),
            pa.array(amt, pa.int64()),
            pa.array([x in ftype for x in tid], pa.bool_()),
            pa.array([ftype.get(x) for x in tid], pa.string()),
            pa.array([label_ts.get(x) for x in tid], pa.int64()),
        ]
        cols = meta + [pa.array(out[:, j]) for j in range(out.shape[1])]
        yield pa.RecordBatch.from_arrays(cols, schema=OUTPUT_SCHEMA), elapsed


def refuse_other_spec(out_dir: Path) -> None:
    """Raise if ``out_dir`` holds a backfill built under another feature spec."""
    old = out_dir / MANIFEST_FILE
    if not old.exists():
        return
    built = json.loads(old.read_text("utf-8")).get("feature_spec_version")
    if built != FEATURE_SPEC_VERSION:
        raise FileExistsError(
            f"{out_dir} holds a spec {built} backfill; the code is {FEATURE_SPEC_VERSION}. "
            "Write the new backfill to another directory (it is not replaced)."
        )


def backfill(dataset: Path, out_dir: Path, params: FeatureParams = PARAMS) -> dict[str, Any]:
    """Write ``features.parquet`` and its manifest; return the manifest.

    Refuses to replace a backfill built under another feature spec: that is someone's
    data from an earlier spec, not a stale copy of this one (write it elsewhere).
    """
    refuse_other_spec(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = load_manifest(dataset)
    wall0 = time.perf_counter()
    engine_ns = 0
    rows = 0
    tmp = out_dir / (FEATURES_FILE + ".tmp")
    with pq.ParquetWriter(tmp, OUTPUT_SCHEMA, compression="zstd") as w:
        for batch, ns in iter_feature_batches(dataset, params):
            w.write_batch(batch)
            engine_ns += ns
            rows += batch.num_rows
    tmp.replace(out_dir / FEATURES_FILE)  # atomic publish: no half-written feature file
    wall = time.perf_counter() - wall0
    manifest = {
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "features": list(FEATURE_NAMES),
        "dataset": src["dataset"],
        "dataset_fingerprint": src["fingerprint"],
        "rows": rows,
        "wall_seconds": round(wall, 2),
        "engine_seconds": round(engine_ns / 1e9, 2),
        "engine_events_per_s": round(rows / (engine_ns / 1e9)) if engine_ns else None,
        "engine_mean_us_per_event": round(engine_ns / 1e3 / rows, 2) if rows else None,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_features_manifest(features_dir: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((features_dir / MANIFEST_FILE).read_text("utf-8"))
    return data
