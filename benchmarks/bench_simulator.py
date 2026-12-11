"""Phase 1 benchmarks: simulator generation throughput and Kafka production throughput.

Usage::

    uv run python benchmarks/bench_simulator.py --kafka localhost:9092 --events 300000

Results are written as JSON to ``benchmarks/results/`` with host details and the git SHA, so
every number in docs/BENCHMARKS.md can be traced to a run.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from confluent_kafka import Producer

from riskpulse.simulator.config import PopulationConfig, SimulatorConfig
from riskpulse.simulator.engine import Simulator
from riskpulse.simulator.output import Formatter
from riskpulse.simulator.pacing import Pacer, RatePacer, UnpacedPacer
from riskpulse.simulator.sinks.kafka import KafkaStreamer, producer_config

RESULTS = Path(__file__).parent / "results"


def _host() -> dict[str, Any]:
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


def bench_generation(repeats: int) -> dict[str, Any]:
    """Columnar generation plus formatting into Arrow tables (no I/O)."""
    cfg = SimulatorConfig(
        days=14, population=PopulationConfig(n_customers=20_000, n_merchants=4_000)
    )
    rates = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sim = Simulator(cfg)
        fmt = Formatter(sim.pop, cfg.seed)
        n = 0
        for day in sim.run():
            fmt.transactions(day.txns)
            n += len(day.txns)
        rates.append(n / (time.perf_counter() - t0))
    return {
        "transactions_per_run": n,
        "txn_per_s_median": round(statistics.median(rates)),
        "txn_per_s_min": round(min(rates)),
        "repeats": repeats,
    }


def bench_kafka(
    bootstrap: str, events: int, rate: float | None = None, prefetch: bool = True
) -> dict[str, Any]:
    """Unpaced = maximum throughput (latency then includes queueing at saturation).
    Paced = latency at a fixed, sustainable load."""
    cfg = SimulatorConfig(population=PopulationConfig(n_customers=50_000, n_merchants=8_000))
    producer = Producer(producer_config(bootstrap, "bench-simulator"))
    pacer: Pacer = RatePacer(rate) if rate else UnpacedPacer()
    stats = KafkaStreamer(cfg, producer, pacer, max_events=events, prefetch=prefetch).run()
    pct = stats.ack_latency_percentile
    return {
        "mode": (f"paced@{rate:.0f}/s" if rate else "unpaced")
        + ("" if prefetch else " (no prefetch)"),
        "ack_latency_ms": {
            "p50": round(pct(50) or 0, 2),
            "p95": round(pct(95) or 0, 2),
            "p99": round(pct(99) or 0, 2),
            "warmup_excluded_s": 1.0,
        },
        "events": stats.transactions + stats.labels,
        "delivered": stats.delivered,
        "failed": stats.failed,
        "wall_seconds": round(stats.wall_seconds, 2),
        "events_per_s": round(stats.events_per_second),
        "producer": {
            k: v
            for k, v in producer_config(bootstrap, "x").items()
            if k in ("acks", "enable.idempotence", "compression.type", "linger.ms")
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kafka", help="bootstrap servers; omit to skip the Kafka benchmark")
    ap.add_argument("--events", type=int, default=300_000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--paced-rate", type=int, default=10_000, help="events/s for the latency run")
    args = ap.parse_args()

    result: dict[str, Any] = {
        "benchmark": "simulator",
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": _host(),
        "generation": bench_generation(args.repeats),
    }
    if args.kafka:
        result["kafka"] = [
            bench_kafka(args.kafka, args.events, prefetch=pf) for pf in (False, True)
        ] + [
            bench_kafka(args.kafka, args.paced_rate * 10, rate=args.paced_rate, prefetch=pf)
            for pf in (False, True)
        ]

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"simulator-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
