"""Shared benchmark helpers: host fingerprint, latency summaries, result files."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

RESULTS = Path(__file__).parent / "results"


def host() -> dict[str, Any]:
    def sh(*cmd: str) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    return {
        "platform": platform.platform(),
        "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "git_sha": sh("git", "rev-parse", "--short", "HEAD"),
    }


def latency_summary(ns: list[int] | np.ndarray) -> dict[str, float]:
    """Percentiles in microseconds."""
    a = np.asarray(ns, dtype=np.float64) / 1e3
    return {
        "n": int(a.size),
        "mean_us": round(float(a.mean()), 2),
        "p50_us": round(float(np.percentile(a, 50)), 2),
        "p95_us": round(float(np.percentile(a, 95)), 2),
        "p99_us": round(float(np.percentile(a, 99)), 2),
        "p999_us": round(float(np.percentile(a, 99.9)), 2),
        "max_us": round(float(a.max()), 2),
    }


def write_result(name: str, result: dict[str, Any]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS / f"{name}-{stamp}.json"
    out.write_text(json.dumps({"host": host(), **result}, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"wrote {out}")
    return out
