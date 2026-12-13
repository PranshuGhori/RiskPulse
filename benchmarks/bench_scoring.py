"""Scoring-path benchmark (ADR-0014 kind: **pipeline**, in process, no Kafka).

Measures what one scoring call costs once a transaction is decoded: the Redis round trip
(T1 Lua script for every transaction + T2 snapshot reads, pipelined) plus feature assembly
plus the champion model, plus the decision-memo write (a second pipelined round trip,
ADR-0032), for micro-batches of 1, 32 and 256 transactions. This is the
ARCHITECTURE §11 target "in-process scoring including the Redis round trip".

Card state is warmed first by replaying the first ``--warm-days`` of the dataset (T2
snapshots published as it goes), so T1 reads realistic state. Measurement uses the
following transactions. A fresh Redis namespace is used and deleted afterwards.

    uv run python benchmarks/bench_scoring.py --dataset data/sim/default
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import redis
from threadpoolctl import threadpool_limits

from common import latency_summary, write_result  # type: ignore[import-not-found]
from riskpulse.config.settings import get_settings
from riskpulse.features.backfill import load_labels
from riskpulse.features.engine import TxnIn
from riskpulse.features.spec import FEATURE_SPEC_VERSION, t2_snapshot
from riskpulse.online import keys
from riskpulse.online.memo import T2_SLICE, Memo
from riskpulse.online.scoring import Models
from riskpulse.online.store import OnlineFeatureStore, publish_t2
from riskpulse.online.t2 import T2Aggregator


def load_txns(dataset: Path, days: int) -> list[TxnIn]:
    parts = sorted((dataset / "transactions").glob("date=*"))[:days]
    out: list[TxnIn] = []
    for part in parts:
        t = pq.read_table(part / "part-0.parquet").sort_by(
            [("event_ts", "ascending"), ("txn_id", "ascending")]
        )
        ts = t.column("event_ts").cast("int64").to_pylist()
        c = {n: t.column(n).to_pylist() for n in t.column_names}
        out += [
            TxnIn(c["txn_id"][i], ts[i], c["card_id"][i], c["merchant_id"][i], c["mcc"][i],
                  c["amount_cents"][i], c["channel"][i] == "ecom", c["lat"][i], c["lon"][i],
                  c["issuer_country"][i], c["merchant_country"][i], c["device_id"][i],
                  c["ip_address"][i])
            for i in range(t.num_rows)
        ]  # fmt: skip
    return out


def main() -> None:  # noqa: PLR0915 - a linear benchmark script
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("data/sim/default"))
    ap.add_argument("--registry", type=Path, default=Path("models/registry-v3"))
    ap.add_argument("--warm-days", type=int, default=2)
    ap.add_argument("--calls", type=int, default=2_000, help="timed calls per batch size")
    ap.add_argument(
        "--engine", choices=("auto", "native", "python"), default="auto",
        help="inference engine (ADR-0019 §5); auto = native when it passes its self-check",
    )  # fmt: skip
    args = ap.parse_args()

    s = get_settings()
    ns = f"{FEATURE_SPEC_VERSION}/bench-scoring-{datetime.now(UTC):%Y%m%dT%H%M%S}"
    r = redis.Redis.from_url(s.redis.url)
    store = OnlineFeatureStore(r, spec=ns)
    models = Models.from_registry(args.registry, args.engine)
    txns = load_txns(args.dataset, args.warm_days + 1)
    labels = load_labels(args.dataset)
    split = next(i for i, t in enumerate(txns) if t.ts >= txns[0].ts + args.warm_days * 86_400_000)
    warm, timed = txns[:split], txns[split:]

    agg = T2Aggregator(retention_ms=None, spec=ns)
    events = sorted([*txns, *[x for x in labels if x.ts <= txns[-1].ts]], key=lambda e: e.ts)
    ei = 0

    def feed(upto: int) -> None:
        nonlocal ei
        while ei < len(events) and events[ei].ts <= upto:
            agg.add(events[ei])
            ei += 1
        writes, wm = agg.advance(upto)
        publish_t2(r, writes, wm, ns)

    t0 = time.perf_counter()
    for i in range(0, len(warm), 500):
        chunk = warm[i : i + 500]
        feed(t2_snapshot(chunk[-1].ts) - 1)
        store.compute(chunk)
    warm_s = time.perf_counter() - t0
    feed(timed[-1].ts)  # T2 fully published: the timed reads are all exact

    results = {}
    pos = 0
    with threadpool_limits(1):
        for size in (1, 32, 256):
            n_calls = min(args.calls, (len(timed) - pos) // size)
            feat_ns, model_ns, memo_ns, total_ns = [], [], [], []
            for _ in range(n_calls):
                batch = timed[pos : pos + size]
                pos += size
                a = time.perf_counter_ns()
                online = store.compute(batch)
                b = time.perf_counter_ns()
                X = np.array([o.features for o in online], np.float32)
                p = models.champion.predict_proba(X)
                codes = models.champion.decide(p, X)
                c = time.perf_counter_ns()
                stamp = datetime.now(UTC).isoformat(timespec="milliseconds")
                memos = [
                    Memo(float(p[i]), int(codes[i]), 0, o.t2.stale_ms,
                         tuple(float(v) for v in X[i, T2_SLICE]), stamp, models.champion_id)
                    for i, o in enumerate(online)
                ]  # fmt: skip
                store.remember(batch, memos)
                d = time.perf_counter_ns()
                feat_ns.append(b - a)
                model_ns.append(c - b)
                memo_ns.append(d - c)
                total_ns.append(d - a)
            tot = latency_summary(total_ns)
            results[f"batch_{size}"] = {
                "calls": n_calls,
                "per_call": tot,
                "features_redis": latency_summary(feat_ns),
                "model": latency_summary(model_ns),
                "memo_redis": latency_summary(memo_ns),
                "per_txn_mean_us": round(tot["mean_us"] / size, 2),
                "txn_per_s_single_thread": round(size / (tot["mean_us"] / 1e6)),
            }

    redis_mem = r.info("memory")["used_memory"] / 2**20
    deleted = sum(r.delete(k) for k in r.scan_iter(match=f"{keys.prefix(ns)}*", count=5_000))
    write_result(
        "scoring",
        {
            "kind": "pipeline",
            "path": "decoded txns → Redis (T1 Lua + T2 reads, 1 pipelined round trip) → "
            "features → champion model + decision policy (1 thread) → decision memos "
            "(1 pipelined round trip, ADR-0032)",
            "champion": models.champion_id,
            "champion_model": type(models.champion.model).__name__,
            "engine": models.engines["champion"]["engine"],
            "engine_mode": args.engine,
            "decision_rules": [r.name for r in getattr(models.champion.policy, "rules", ())],
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "warm_transactions": len(warm),
            "warm_seconds": round(warm_s, 1),
            "redis_used_memory_mb_after_warm": round(redis_mem, 1),
            "redis_keys_deleted": deleted,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
