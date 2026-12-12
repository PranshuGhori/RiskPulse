"""Model backends: in-process scoring against the same bundle behind HTTP (ADR-0029).

What this measures:
- **In-process:** ``InProcessBackend``, the streaming scorer's path.
- **HTTP (process):** the ``/invocations`` contract served by uvicorn in a local process.
- **HTTP (container):** the same contract served by the SageMaker image (``docker run IMAGE
  serve``), on loopback.

Client-side latency per request, sequential, single client, at batch sizes 1 and 256. The
same rows, the same bundle and the same engine are used throughout.

What it does **not** measure: a SageMaker endpoint. That needs AWS, costs money, and adds
network distance, TLS and the SageMaker front end. Its latency is not inferred from these
numbers; they are a lower bound on the HTTP overhead, not an estimate of it.

    uv run --extra ml --extra serve python benchmarks/bench_backends.py \
        --registry models/registry-v3 --features data/features/exp6b-control --out FILE
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn

from riskpulse.ml.data import load_split
from riskpulse.observability.logging import configure_logging
from riskpulse.retraining.controller import NO_CUTOFF
from riskpulse.serving.app import create_app
from riskpulse.serving.aws import package_registry
from riskpulse.serving.backend import HttpBackend, InProcessBackend
from riskpulse.serving.model import ServedModel


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait(http: HttpBackend, what: str, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while not http.ping():
        if time.monotonic() > deadline:
            raise RuntimeError(f"{what} did not answer /ping")
        time.sleep(0.1)


def measure(backend: Any, X: np.ndarray, batch: int, n: int, warmup: int) -> dict[str, Any]:
    rng = np.random.default_rng(batch)
    starts = rng.integers(0, len(X) - batch, n + warmup)
    lat = []
    for i, s in enumerate(starts):
        x = X[s : s + batch]
        t0 = time.perf_counter_ns()
        backend.score(x)
        dt = time.perf_counter_ns() - t0
        if i >= warmup:
            lat.append(dt / 1e6)
    a = np.asarray(lat)
    return {
        "batch": batch, "requests": n,
        "p50_ms": round(float(np.percentile(a, 50)), 4),
        "p90_ms": round(float(np.percentile(a, 90)), 4),
        "p99_ms": round(float(np.percentile(a, 99)), 4),
        "mean_ms": round(float(a.mean()), 4),
        "rows_per_s": round(batch * len(a) / (a.sum() / 1e3)),
    }  # fmt: skip


def _container(
    args: Any, model: ServedModel, X: np.ndarray, results: dict[str, Any], run: Any
) -> None:
    """The SageMaker image, serving the packaged artifact on loopback."""
    with tempfile.TemporaryDirectory() as tmp:
        art = Path(tmp) / "model.tar.gz"
        package_registry(args.registry, art)
        model_dir = Path(tmp) / "model"
        model_dir.mkdir()
        subprocess.run(["tar", "-xzf", str(art), "-C", str(model_dir)], check=True)  # noqa: S607
        for p in [model_dir, *model_dir.rglob("*")]:
            p.chmod(0o755 if p.is_dir() else 0o644)
        cport = _port()
        name = f"rp-bench-sm-{cport}"
        subprocess.run(
            ["docker", "run", "-d", "--rm", "--name", name, "-p", f"127.0.0.1:{cport}:8080",  # noqa: S607
             "-v", f"{model_dir}:/opt/ml/model:ro", args.image, "serve"],
            check=True, capture_output=True,
        )  # fmt: skip
        try:
            chttp = HttpBackend(f"http://127.0.0.1:{cport}", timeout_s=5)
            _wait(chttp, "container")
            p_local, c_local, _ = InProcessBackend(model).score(X[:1000])
            p_c, c_c, v_c = chttp.score(X[:1000])
            results["container_agreement"] = {
                "rows": 1000, "max_abs_dp": float(np.abs(p_local - p_c).max()),
                "decisions_equal": bool(np.array_equal(c_local, c_c)), "model_version": v_c,
            }  # fmt: skip
            print(json.dumps(results["container_agreement"]), flush=True)
            run("http_container", chttp)
            chttp.close()
        finally:
            subprocess.run(["docker", "stop", name], capture_output=True, check=False)  # noqa: S607


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, default=Path("models/registry-v3"))
    ap.add_argument("--features", type=Path, default=Path("data/features/exp6b-control"))
    ap.add_argument("--day", type=int, default=100)
    ap.add_argument("--image", default="riskpulse-sagemaker:local")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    configure_logging("bench-backends", "INFO")  # as the container runs: no per-request lines

    X = load_split(args.features, "bench", (args.day, args.day + 1), NO_CUTOFF).X
    model = ServedModel.from_dir(args.registry)
    plan = [(1, 2000, 200), (256, 300, 30)]
    results: dict[str, Any] = {
        "bundle": model.bundle_id, "engine": model.engine, "rows_available": len(X),
        "machine": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "note": "loopback only; a SageMaker endpoint is not measured",
        "backends": {},
    }  # fmt: skip

    def run(name: str, backend: Any) -> None:
        reps = [[measure(backend, X, b, n, w) for b, n, w in plan] for _ in range(args.reps)]
        results["backends"][name] = reps
        for r in reps[-1]:
            print(json.dumps({"backend": name, **r}), flush=True)

    run("in_process", InProcessBackend(model))

    port = _port()
    cfg = uvicorn.Config(create_app(args.registry), host="127.0.0.1", port=port,
                         log_level="warning", access_log=False)  # fmt: skip
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    http = HttpBackend(f"http://127.0.0.1:{port}")
    _wait(http, "uvicorn")
    run("http_process", http)
    http.close()
    server.should_exit = True
    t.join(5)

    _container(args, model, X, results, run)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"written": str(args.out)}))


if __name__ == "__main__":
    main()
