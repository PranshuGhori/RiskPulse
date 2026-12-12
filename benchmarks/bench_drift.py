"""Drift monitor cost in the scorer (ADR-0014 kind: **component**; ADR-0021 §3).

Times the two halves of ``DriftMonitor``: ``observe`` on the scoring path (it only buffers),
for the micro-batch sizes the scorer sees, and ``flush`` after the commit (bin assignment,
ring-buffer update and, when due, the PSI export), per flush of 256 one-row batches.

The profile is fitted on validation rows of a spec-v3 backfill, and the rows observed come
from the training window (never the test window), drawn with a fixed seed. The window is
pre-filled, so every flush also evicts rows. A second series exports PSI on every flush,
which bounds the worst case.

    uv run python benchmarks/bench_drift.py --features data/features/default-v3
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from common import latency_summary, write_result  # type: ignore[import-not-found]
from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.ml.data import load_split
from riskpulse.monitoring.drift import build_profile
from riskpulse.online.scoring import DriftMonitor

BATCHES = (1, 8, 32, 256)
SEED = 20261212
NO_CUTOFF = 2**62  # labels are not read


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--calls", type=int, default=20_000)
    ap.add_argument("--window", type=int, default=50_000)
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    ref = load_split(args.features, "valid", (28, 35), NO_CUTOFF).X
    scores = rng.random(len(ref))
    profile = build_profile(
        ref, window="valid 28-35", feature_spec_version=FEATURE_SPEC_VERSION, scores=scores,
        decisions=(scores > 0.99).astype(np.int8), review_code=1, decline_code=2,
    )  # fmt: skip
    X = load_split(args.features, "train", (14, 21), NO_CUTOFF).X
    X = X[rng.choice(len(X), 200_000, replace=False)]
    p = rng.random(len(X))
    codes = (p > 0.99).astype(np.int8)

    result: dict[str, object] = {"window": args.window, "features": int(X.shape[1])}
    # 1. On the scoring path: observe() only buffers.
    path = {}
    for b in BATCHES:
        mon = DriftMonitor(profile, window=args.window, flush_rows=10**9, flush_every_s=1e9)
        ns = []
        for i in range(min(args.calls, 200_000 // b)):
            lo = (i * b) % (len(X) - b)
            t0 = time.perf_counter_ns()
            mon.observe(X[lo : lo + b], p[lo : lo + b], codes[lo : lo + b])
            ns.append(time.perf_counter_ns() - t0)
        path[str(b)] = latency_summary(ns)
    result["observe_on_scoring_path"] = path
    # 2. After the commit: one flush of 256 one-row batches (the default row bound), into a
    #    full window, without and with the PSI export.
    for label, every in (("flush_256_one_row_batches", 1e9), ("flush_256_and_export", 0.0)):
        mon = DriftMonitor(profile, window=args.window, export_every_s=every, flush_rows=256)
        mon.observe(X[: args.window], p[: args.window], codes[: args.window])
        mon.flush(force=True)  # fill the window
        ns = []
        for i in range(2_000):
            base = (i * 256) % (len(X) - 256)
            for j in range(256):
                k = base + j
                mon.observe(X[k : k + 1], p[k : k + 1], codes[k : k + 1])
            t0 = time.perf_counter_ns()
            mon.flush()
            ns.append(time.perf_counter_ns() - t0)
        s = latency_summary(ns)
        s["per_row_us"] = round(s["p50_us"] / 256, 3)
        result[label] = s
    write_result("drift", result)


if __name__ == "__main__":
    main()
