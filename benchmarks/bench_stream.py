"""End-to-end streaming benchmark (ADR-0014 kind: **end-to-end**).

Path measured: simulator producer → Kafka ``txn.raw`` → scoring worker(s) (Redis T1 Lua +
T2 snapshot read in one round trip, model, decision) → Kafka ``txn.scored`` → this
process's consumer. The T2 aggregator runs alongside, consuming the same stream.

Every service is a separate OS process started from the CLI, as in deployment. Latency is
wall clock from the producer's ``produce()`` call (header ``sent_at_us``) to receipt of the
scored record here; both ends use this host's clock.

Isolation: a fresh Redis namespace and fresh consumer groups per run, positioned at the
topics' current end offsets, so old data in the topics is never read. The namespace is
deleted afterwards. Nothing outside RiskPulse's own Redis and Kafka is touched.

    uv run python benchmarks/bench_stream.py --events 300000 --rate 5000 --scorers 1
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import redis
from confluent_kafka import Consumer

from common import host, write_result  # type: ignore[import-not-found]
from riskpulse.config.settings import get_settings
from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.infra.topics import TXN_RAW, TXN_SCORED
from riskpulse.online import keys
from riskpulse.online.kafka_util import end_offsets, start_group_at

ROOT = Path(__file__).resolve().parents[1]


def _rss_mb(pids: list[int]) -> dict[int, float]:
    out = {}
    for pid in pids:
        try:
            r = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                               text=True, check=False)  # fmt: skip
            out[pid] = int(r.stdout.strip() or 0) / 1024
        except (OSError, ValueError):
            out[pid] = 0.0
    return out


def _slope(series: list[tuple[float, float]]) -> float | None:
    """Least-squares RSS slope in MB/hour over the last 80 % of the samples."""
    pts = series[len(series) // 5 :]
    if len(pts) < 3:
        return None
    t, mb = np.asarray(pts, dtype=np.float64).T
    return round(float(np.polyfit(t / 3600.0, mb, 1)[0]), 2)


def _per_minute(recv: np.ndarray, lat_us: np.ndarray) -> list[dict[str, float]]:
    """p50/p99 end-to-end latency per wall-clock minute: lag growth shows as a rising p99."""
    if not len(recv):
        return []
    minute = ((recv - recv.min()) // 60).astype(int)
    out = []
    for m in range(int(minute.max()) + 1):
        x = lat_us[minute == m] / 1e3
        if len(x):
            out.append({"minute": m, "n": len(x), "p50": round(float(np.percentile(x, 50)), 2),
                        "p99": round(float(np.percentile(x, 99)), 2)})  # fmt: skip
    return out


def _cli(*args: str, env: dict[str, str], log: Path) -> subprocess.Popen[bytes]:
    fh = log.open("wb")
    exe = Path(sys.executable).parent / "riskpulse"  # the project's console script
    return subprocess.Popen([str(exe), *args], cwd=ROOT, env=env, stdout=fh, stderr=fh)


def main() -> None:  # noqa: PLR0912, PLR0915 - a linear benchmark script
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=300_000, help="events to produce (txn + label)")
    ap.add_argument("--rate", type=float, default=5_000)
    ap.add_argument("--speedup", type=float, default=None, help="event-time pacing instead")
    ap.add_argument("--scorers", type=int, default=1)
    ap.add_argument("--batch-max", type=int, default=500)
    ap.add_argument("--config", default="configs/simulator/default.yaml")
    ap.add_argument("--warmup-s", type=float, default=5.0, help="excluded from latency stats")
    ap.add_argument("--timeout-s", type=float, default=900)
    # T2 version retention in event time; time-compressed replays need more than live does
    ap.add_argument("--retention-s", type=float, default=6 * 3600)
    ap.add_argument("--name", default="stream")
    ap.add_argument("--series-every-s", type=float, default=30.0,
                    help="soak: RSS and Redis-memory sample interval")  # fmt: skip
    args = ap.parse_args()

    s = get_settings()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    ns = f"{FEATURE_SPEC_VERSION}/bench-{stamp}"
    run_dir = Path(tempfile.mkdtemp(prefix=f"riskpulse-bench-{stamp}-"))  # logs, checkpoint
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    boot = s.kafka.bootstrap_servers

    # 1. position fresh groups at the current end of the topics
    start = end_offsets(boot, [TXN_RAW.name, TXN_SCORED.name])
    g_score, g_bench = f"bench-scorer-{stamp}", f"bench-sink-{stamp}"
    start_group_at(boot, g_score, [tp for tp in start if tp.topic == TXN_RAW.name])
    start_group_at(boot, g_bench, [tp for tp in start if tp.topic == TXN_SCORED.name])

    # 2. services: aggregator (assigns at the current end) and scorers
    procs: dict[str, subprocess.Popen[bytes]] = {}
    procs["t2"] = _cli(
        "stream", "t2", "--namespace", ns, "--start", "latest", "--group", f"bench-t2-{stamp}",
        "--checkpoint", str(run_dir / "t2.pkl"), "--retention-s", str(args.retention_s),
        env=env, log=run_dir / "t2.log",
    )  # fmt: skip
    for i in range(args.scorers):
        procs[f"scorer{i}"] = _cli(
            "stream", "score", "--namespace", ns, "--group", g_score,
            "--batch-max", str(args.batch_max),
            env={**env, "RISKPULSE_OBSERVABILITY__METRICS_PORT": str(9110 + i)},
            log=run_dir / f"scorer{i}.log",
        )  # fmt: skip
    time.sleep(8.0)  # model load, script load, group join
    for name, p in procs.items():
        if p.poll() is not None:
            sys.exit(f"{name} exited early; see {run_dir}/{name}.log")

    # 3. measurement consumer
    sink = Consumer({"bootstrap.servers": boot, "group.id": g_bench, "enable.auto.commit": False,
                     "auto.offset.reset": "earliest", "fetch.wait.max.ms": 5})  # fmt: skip
    sink.subscribe([TXN_SCORED.name])
    for _ in range(50):
        sink.poll(0.1)
        if sink.assignment():
            break

    # 4. producer
    pace = ["--speedup", str(args.speedup)] if args.speedup else ["--rate", str(args.rate)]
    t_prod0 = time.time()
    prod = _cli("sim", "stream", "--config", args.config, "--max-events", str(args.events),
                *pace, env=env, log=run_dir / "producer.log")  # fmt: skip

    seen: set[str] = set()
    lat_us: list[int] = []
    to_out_us: list[int] = []
    worker_us: list[int] = []
    recv_at: list[float] = []
    stale_ms: list[int] = []
    degraded = replayed = 0
    ev_lo, ev_hi = 1 << 62, 0
    rss_peak: dict[str, float] = {}
    rss_series: dict[str, list[tuple[float, float]]] = {}
    redis_series: list[tuple[float, float]] = []
    pid_names = {p.pid: n for n, p in {**procs, "producer": prod}.items()}
    rcli = redis.Redis.from_url(s.redis.url)

    def sample_rss() -> None:
        last = 0.0
        while prod.poll() is None or not done.is_set():
            now = time.time()
            keep = now - last >= args.series_every_s
            for pid, mb in _rss_mb(list(pid_names)).items():
                n = pid_names[pid]
                rss_peak[n] = max(rss_peak.get(n, 0.0), mb)
                if keep:
                    rss_series.setdefault(n, []).append((round(now - t_prod0, 1), round(mb, 1)))
            if keep:
                last = now
                try:
                    used = rcli.info("memory")["used_memory"] / 2**20
                    redis_series.append((round(now - t_prod0, 1), round(used, 1)))
                except redis.RedisError:
                    redis_series.append((round(now - t_prod0, 1), float("nan")))
            if done.wait(1.0):
                return

    done = threading.Event()
    threading.Thread(target=sample_rss, daemon=True).start()
    deadline = time.time() + args.timeout_s
    expected: int | None = None
    while time.time() < deadline:
        # A short timeout: consume() blocks until the batch is full or the timeout expires,
        # and that wait would otherwise be counted as pipeline latency.
        for msg in sink.consume(500, 0.002):
            if msg.error():
                continue
            now_us = time.time_ns() // 1000
            hdr = dict(msg.headers() or [])
            body = orjson.loads(msg.value() or b"{}")
            tid = body["txn_id"]
            if tid in seen:
                continue
            seen.add(tid)
            if "sent_at_us" in hdr:
                sent = int(hdr["sent_at_us"])
                lat_us.append(now_us - sent)
                recv_at.append(now_us / 1e6)
                to_out_us.append(msg.timestamp()[1] * 1000 - sent)  # scorer's produce time
            worker_us.append(int(body["latency_us"]))
            ev_ms = int(datetime.fromisoformat(body["event_ts"]).timestamp() * 1000)
            ev_lo, ev_hi = min(ev_lo, ev_ms), max(ev_hi, ev_ms)
            if body.get("t2_stale_ms") is not None:
                stale_ms.append(int(body["t2_stale_ms"]))
            degraded += bool(body["degraded"])
            replayed += bool(body.get("replayed"))
        if prod.poll() is not None and expected is None:
            out = (run_dir / "producer.log").read_text()
            line = next((x for x in out.splitlines() if x.startswith("{")), "{}")
            expected = int(orjson.loads(line).get("transactions", 0)) or None
        if expected is not None and len(seen) >= expected:
            break
    done.set()
    t_end = time.time()

    for p in procs.values():
        p.send_signal(signal.SIGTERM)
    for p in procs.values():
        p.wait(timeout=60)
    sink.close()
    r = redis.Redis.from_url(s.redis.url)
    redis_mem = r.info("memory")["used_memory"] / 2**20
    deleted = 0
    for k in r.scan_iter(match=f"{keys.prefix(ns)}*", count=5_000):
        deleted += r.delete(k)

    t2_log = re.sub(r"\x1b\[[0-9;]*m", "", (run_dir / "t2.log").read_text())
    late = re.search(r"t2_stopped.*?late=(\d+)", t2_log)
    lat = np.asarray(lat_us, dtype=np.float64)
    recv = np.asarray(recv_at)
    keep = recv >= recv.min() + args.warmup_s if len(recv) else np.zeros(0, bool)
    steady = lat[keep]
    steady_out = np.asarray(to_out_us, dtype=np.float64)[keep]
    span = (recv.max() - recv.min()) if len(recv) else 0.0
    st = np.asarray(stale_ms, dtype=np.float64)
    # Event time runs faster than wall time in a replay; T2 staleness is in event time.
    compression = ((ev_hi - ev_lo) / 1000.0) / span if span else float("nan")

    def pct(a: np.ndarray, q: float) -> float:
        return round(float(np.percentile(a, q)), 2) if a.size else float("nan")

    result: dict[str, Any] = {
        "kind": "end-to-end",
        "path": "producer → txn.raw → scorer(s) [Redis T1+T2, model] → txn.scored → consumer",
        "config": {**vars(args), "namespace": ns, "feature_spec_version": FEATURE_SPEC_VERSION},
        "produced_transactions": expected,
        "scored_unique": len(seen),
        "lost": (expected - len(seen)) if expected else None,
        "throughput_txn_per_s": round(len(seen) / span, 1) if span else None,
        "producer_wall_s": round(t_end - t_prod0, 1),
        "e2e_latency_ms_steady": {
            "n": int(steady.size), "p50": pct(steady / 1e3, 50), "p95": pct(steady / 1e3, 95),
            "p99": pct(steady / 1e3, 99), "p999": pct(steady / 1e3, 99.9),
            "max": pct(steady / 1e3, 100),
        },
        # sent → the scorer's produce() call (CreateTime, ms resolution): excludes the
        # output topic and the measuring consumer
        "to_scored_produce_ms_steady": {
            "p50": pct(steady_out / 1e3, 50), "p95": pct(steady_out / 1e3, 95),
            "p99": pct(steady_out / 1e3, 99), "max": pct(steady_out / 1e3, 100),
        },
        "worker_batch_latency_ms": {
            "p50": pct(np.asarray(worker_us) / 1e3, 50),
            "p99": pct(np.asarray(worker_us) / 1e3, 99),
        },
        "t2": {
            "exact_share": round(float((st == 0).mean()), 4) if st.size else None,
            # events that arrived behind the published watermark (folded into the next
            # snapshot): 0 means every published snapshot equals the reference's
            "late_events": int(late.group(1)) if late else None,
            "stale_event_ms_p50": pct(st, 50), "stale_event_ms_p99": pct(st, 99),
            "time_compression": round(compression, 1),
            "stale_wall_ms_equiv_p50": round(pct(st, 50) / compression, 2) if st.size else None,
            "stale_wall_ms_equiv_p99": round(pct(st, 99) / compression, 2) if st.size else None,
        },
        "degraded": degraded,
        "replayed": replayed,
        "peak_rss_mb": {k: round(v, 1) for k, v in rss_peak.items()},
        # soak: RSS trend per process after the first 20 % of the run (MB per hour of wall
        # time; a leak shows as a steady positive slope), and the sampled series
        "rss_slope_mb_per_h": {n: _slope(v) for n, v in rss_series.items()},
        "rss_series_mb": rss_series,
        "redis_used_memory_series_mb": redis_series,
        "e2e_latency_ms_per_minute": _per_minute(recv[keep] if len(recv) else recv, steady),
        "redis_used_memory_mb": round(redis_mem, 1),
        "redis_keys_deleted": deleted,
    }  # fmt: skip
    result["host_extra"] = host()
    write_result(args.name, result)
    print(f"service logs: {run_dir}")  # machine-specific: printed, not recorded


if __name__ == "__main__":
    main()
