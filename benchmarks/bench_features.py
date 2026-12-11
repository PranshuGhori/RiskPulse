"""Component benchmark: the reference feature engine (Python), in process.

Measures what one engine instance costs per transaction when replaying a dataset in
canonical order: per-event latency distribution and sustained throughput, with the
replay-safety dedupe store on (as online) and off (as in backfill). No I/O, no Kafka,
no Redis: this is the **component** figure. Online scoring adds network round trips, and
Phase 3 measures it end to end.

Usage::

    uv run python benchmarks/bench_features.py --dataset data/sim/default --days 14 --repeats 3
"""

from __future__ import annotations

import argparse
import gc
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import latency_summary, write_result
from riskpulse.features.backfill import _day_transactions, _partitions, load_labels
from riskpulse.features.engine import FeatureEngine, TxnIn
from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.simulator.sinks.parquet import load_manifest


def _stream(dataset: Path, max_days: int | None) -> list[TxnIn]:
    out: list[TxnIn] = []
    for part in _partitions(dataset / "transactions")[:max_days]:
        t = _day_transactions(part)
        cols = {c: t.column(c).to_pylist() for c in t.column_names}
        ts = [int(x.timestamp() * 1000) for x in cols["event_ts"]]
        out.extend(
            TxnIn(
                cols["txn_id"][i], ts[i], cols["card_id"][i], cols["merchant_id"][i],
                cols["mcc"][i], cols["amount_cents"][i], cols["channel"][i] == "ecom",
                cols["lat"][i], cols["lon"][i], cols["issuer_country"][i],
                cols["merchant_country"][i], cols["device_id"][i], cols["ip_address"][i],
            )
            for i in range(t.num_rows)
        )  # fmt: skip
    return out


def run_once(stream: list[TxnIn], labels: list[Any], dedupe: bool) -> dict[str, Any]:
    eng = FeatureEngine(dedupe_ttl_ms=86_400_000 if dedupe else None)
    lat = np.empty(len(stream), dtype=np.int64)
    li, nl = 0, len(labels)
    clock = time.perf_counter_ns
    gc.collect()
    t0 = clock()
    for i, t in enumerate(stream):
        while li < nl and labels[li].ts <= t.ts:
            eng.on_label(labels[li])
            li += 1
        s = clock()
        eng.on_transaction(t)
        lat[i] = clock() - s
    wall = (clock() - t0) / 1e9
    return {
        "events": len(stream),
        "events_per_s": round(len(stream) / wall),
        **latency_summary(lat),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("data/sim/small"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--days", type=int, default=None, help="replay only the first N days")
    a = ap.parse_args()
    man = load_manifest(a.dataset)
    stream = _stream(a.dataset, a.days)
    labels = [lab for lab in load_labels(a.dataset) if lab.ts <= stream[-1].ts]
    runs: dict[str, list[dict[str, Any]]] = {"dedupe_on": [], "dedupe_off": []}
    for _ in range(a.repeats):
        runs["dedupe_on"].append(run_once(stream, labels, dedupe=True))
        runs["dedupe_off"].append(run_once(stream, labels, dedupe=False))
    best = {k: min(v, key=lambda r: r["p50_us"]) for k, v in runs.items()}
    write_result(
        "features",
        {
            "component": "reference feature engine (pure Python, single thread, in process)",
            "dataset": man["dataset"],
            "dataset_fingerprint": man["fingerprint"],
            "days_replayed": a.days or man["config"]["days"],
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "repeats": a.repeats,
            "best_of_repeats": best,
            "all_runs": runs,
            "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
        },
    )


if __name__ == "__main__":
    main()
