"""Inference benchmark: Python reference vs rp_native (ADR-0014 kind: **component**; ADR-0019 §6).

For each bundle, on the same rows drawn with a fixed seed from the **validation** window
(never the test window), one thread:

* ``python``: ``decide(predict_proba(x), x)`` on the reference scorer;
* ``native``: the same call on the native scorer (engine + the bundle's decision policy);
* ``native_engine``: ``Engine.predict`` alone, through the binding (no decision policy);
* ``cpp``: the standalone C++ benchmark (``rp_bench``), no Python at all, if built.

Single-row: warm-up, then ``--calls`` calls cycling through the rows. Batches of 1, 8, 32,
256 and 1,024 rows. Each configuration runs ``--repeats`` times; the result keeps every
repeat and reports the median with the min-max spread.

    make native-tools   # builds build/native-release/rp_bench
    uv run python benchmarks/bench_inference.py --features data/features/default
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from common import latency_summary, write_result  # type: ignore[import-not-found]
from riskpulse.features.backfill import DAY_MS
from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.ml.data import TemporalSplit, load_split, start_ms_of
from riskpulse.ml.native import export, select_engine
from riskpulse.ml.registry import Registry

BATCHES = (1, 8, 32, 256, 1024)
SEED = 20261211


def _single(fn: Callable[[np.ndarray], Any], X: np.ndarray, calls: int, warmup: int) -> list[int]:
    n = len(X)
    for i in range(warmup):
        fn(X[i % n : i % n + 1])
    out = []
    for i in range(calls):
        x = X[i % n : i % n + 1]
        t0 = time.perf_counter_ns()
        fn(x)
        out.append(time.perf_counter_ns() - t0)
    return out


def _batches(fn: Callable[[np.ndarray], Any], X: np.ndarray, budget_rows: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for b in BATCHES:
        reps = max(100, min(5000, budget_rows // b))
        times = []
        start = 0
        for r in range(reps + 10):
            if start + b > len(X):
                start = 0
            t0 = time.perf_counter_ns()
            fn(X[start : start + b])
            if r >= 10:
                times.append(time.perf_counter_ns() - t0)
            start += b
        s = latency_summary(times)
        out[str(b)] = {
            "calls": reps,
            "p50_us": s["p50_us"],
            "p99_us": s["p99_us"],
            "rows_per_s": round(b * reps / (sum(times) / 1e9)),
        }
    return out


def _median_spread(runs: list[dict[str, Any]], key: str) -> dict[str, float]:
    v = sorted(r[key] for r in runs)
    return {"median": v[len(v) // 2], "min": v[0], "max": v[-1]}


def _cpp(bench: Path, blob: bytes, X: np.ndarray, calls: int, repeats: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as d:
        model, rows = Path(d) / "model.rpne", Path(d) / "rows.f32"
        model.write_bytes(blob)
        rows.write_bytes(np.ascontiguousarray(X, dtype=np.float32).tobytes())
        runs = []
        for _ in range(repeats):
            out = subprocess.run(
                [str(bench), str(model), str(rows), str(calls)],
                capture_output=True, text=True, check=True,
            )  # fmt: skip
            runs.append(json.loads(out.stdout))
    singles = [r["single"] for r in runs]
    return {
        "single": {k: _median_spread(singles, k) for k in ("p50_us", "p99_us", "p999_us")},
        "batches": {b: runs[len(runs) // 2]["batches"][b] for b in runs[0]["batches"]},
        "runs": runs,
    }


def _compiler() -> str:
    try:
        out = subprocess.run(["c++", "--version"], capture_output=True, text=True, check=True)  # noqa: S607
        return out.stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=Path("data/features/default"))
    ap.add_argument("--registry", type=Path, default=Path("models/registry-v3"))
    ap.add_argument("--bundles", default="champion,degraded", help="ids, or champion/degraded")
    ap.add_argument("--rows", type=int, default=8192, help="validation rows sampled")
    ap.add_argument("--calls", type=int, default=20_000, help="single-row calls per repeat")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cpp-bench", type=Path, default=Path("build/native-release/rp_bench"))
    args = ap.parse_args()

    split = TemporalSplit()
    cutoff = start_ms_of(args.features) + split.label_cutoff_day * DAY_MS
    valid = load_split(args.features, "valid", split.valid_days, cutoff)
    rng = np.random.default_rng(SEED)
    X = np.ascontiguousarray(valid.X[np.sort(rng.choice(valid.n, size=args.rows, replace=False))])

    reg = Registry(args.registry)
    ids = {"champion": reg.champion(), "degraded": reg.degraded()}
    results: dict[str, Any] = {}
    with threadpool_limits(1):
        for name in args.bundles.split(","):
            bid = ids.get(name) or name
            if bid is None:
                raise SystemExit(f"registry has no {name}")
            reference = reg.load(bid).single_threaded()
            native, info = select_engine(reference, "native")
            engines: dict[str, Callable[[np.ndarray], Any]] = {
                "python": lambda x, s=reference: s.decide(s.predict_proba(x), x),
                "native": lambda x, s=native: s.decide(s.predict_proba(x), x),
                "native_engine": native.engine.predict,
            }
            per: dict[str, Any] = {}
            for ename, fn in engines.items():
                runs = []
                for _ in range(args.repeats):
                    single = latency_summary(_single(fn, X, args.calls, 2000))
                    runs.append({**single, "batches": _batches(fn, X, 200_000)})
                per[ename] = {
                    "single": {k: _median_spread(runs, k) for k in ("p50_us", "p99_us", "p999_us")},
                    "batches_median_run": runs[len(runs) // 2]["batches"],
                    "runs": runs,
                }
            if args.cpp_bench.exists():
                per["cpp"] = _cpp(args.cpp_bench, export(reference)[0], X, args.calls, args.repeats)
            py, nat = per["python"]["single"]["p50_us"]["median"], per["native"]["single"]
            results[name] = {
                "bundle": bid,
                "model": type(reference.model).__name__,
                "calibration": reference.calibrator.method,
                "decision_rules": [r.name for r in getattr(reference.policy, "rules", ())],
                "blob_bytes": info["blob_bytes"],
                "self_check": info["self_check"],
                "speedup_single_p50": round(py / nat["p50_us"]["median"], 1),
                **per,
            }
    write_result(
        "inference",
        {
            "kind": "component",
            "path": "feature rows (validation window) → model → calibrated probability → "
            "decision policy, 1 thread; python reference vs rp_native",
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "rows": len(X),
            "rows_from": {"window": "valid", "days": list(split.valid_days), "seed": SEED},
            "calls": args.calls,
            "repeats": args.repeats,
            "compiler": _compiler(),
            "flags": "-O3 -ffp-contract=off (no -ffast-math), C++20",
            "cpp_bench": str(args.cpp_bench) if args.cpp_bench.exists() else None,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
