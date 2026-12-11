"""Component benchmark: model inference latency and batch throughput, in process.

Single-row latency is what the online scorer pays per transaction: one feature vector,
model plus calibrator, no network. Batch throughput is the backfill/offline figure. Both
exclude feature computation (bench_features.py) and all I/O. End-to-end latency (Kafka ->
features -> score -> Kafka) is a Phase 3 measurement and is never quoted from here.

Models are refit on the same training window as the Phase 2 experiment, for
reproducibility from the dataset alone.

Usage::

    uv run python benchmarks/bench_models.py --features data/features/default
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import latency_summary, write_result
from riskpulse.features.backfill import load_features_manifest
from riskpulse.ml import models as zoo
from riskpulse.ml.calibration import select_calibrator
from riskpulse.ml.data import TemporalSplit, load_splits
from riskpulse.ml.scorer import Scorer

BATCH_SIZES = (1, 32, 1024, 65_536)


def build(features: Path) -> tuple[dict[str, Scorer], np.ndarray]:
    splits = load_splits(features, TemporalSplit(), neg_sample_rate=0.2, seed=0)
    tr, va, te = splits["train"], splits["valid"], splits["test"]
    factories = {
        "rules": zoo.RulesModel,
        "logreg": lambda: zoo.logreg(1.0),
        "random_forest": lambda: zoo.random_forest(0, n_jobs=1),
        "hgb": lambda: zoo.hgb("hgb", learning_rate=0.1, max_iter=300, max_leaf_nodes=63),
    }
    scorers = {}
    for name, f in factories.items():
        m = f()
        m.fit(tr.X, tr.y_asof, tr.weight)
        cal, _ = select_calibrator(m.score(va.X), va.y_asof, va.ts_ms)
        scorers[name] = Scorer(m, cal)
    return scorers, te.X


def single_row(s: Scorer, X: np.ndarray, n: int) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    rows = X[rng.integers(0, len(X), n)]
    for i in range(min(200, n)):  # warm-up
        s.predict_proba(rows[i : i + 1])
    lat = np.empty(n, dtype=np.int64)
    clock = time.perf_counter_ns
    for i in range(n):
        r = rows[i : i + 1]
        t0 = clock()
        s.predict_proba(r)
        lat[i] = clock() - t0
    return latency_summary(lat)


def batch(s: Scorer, X: np.ndarray) -> dict[str, float]:
    out = {}
    for b in BATCH_SIZES:
        n = min(len(X), max(b * 20, 200_000))
        reps = max(1, n // b)
        t0 = time.perf_counter()
        for k in range(reps):
            i = (k * b) % (len(X) - b)
            s.predict_proba(X[i : i + b])
        dt = time.perf_counter() - t0
        out[f"rows_per_s_batch_{b}"] = round(reps * b / dt)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/features/default"))
    ap.add_argument("--single-rows", type=int, default=3000)
    a = ap.parse_args()
    man = load_features_manifest(a.features)
    scorers, X = build(a.features)
    results = {
        name: {"single_row": single_row(s, X, a.single_rows), "batch": batch(s, X)}
        for name, s in scorers.items()
    }
    write_result(
        "models",
        {
            "component": "model + calibrator inference (scikit-learn, in process, 1 thread "
            "for RF; HGB uses OpenMP)",
            "dataset": man["dataset"],
            "dataset_fingerprint": man["dataset_fingerprint"],
            "feature_spec_version": man["feature_spec_version"],
            "models": results,
        },
    )


if __name__ == "__main__":
    main()
