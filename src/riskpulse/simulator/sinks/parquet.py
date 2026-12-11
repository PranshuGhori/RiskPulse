"""Batch sink: a partitioned Parquet dataset plus a manifest that makes it reproducible.

Layout::

    <out>/
      manifest.json
      entities/customers.parquet, entities/merchants.parquet
      transactions/date=YYYY-MM-DD/part-0.parquet   # event-time ordered
      labels/date=YYYY-MM-DD/part-0.parquet         # reported labels, by transaction day
      ground_truth/date=YYYY-MM-DD/part-0.parquet   # every fraud and dispute, with fraud type

``ground_truth`` holds information a real bank never has: unreported fraud and the fraud
type of each transaction. It exists for evaluation and analysis only. Training must use
``labels`` and respect ``label_ts`` (see ARCHITECTURE §5).

The manifest records the config, seed, code version, row counts and the SHA-256 of every
file. Its ``fingerprint`` hashes only content, never timestamps, so two runs with the same
config produce the same fingerprint. The determinism test relies on this.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from riskpulse import __version__
from riskpulse.observability.logging import get_logger
from riskpulse.simulator.config import FRAUD_NAMES, SimulatorConfig
from riskpulse.simulator.engine import Simulator
from riskpulse.simulator.output import Formatter

log = get_logger(__name__)

MANIFEST = "manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - fixed command, no user input
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _write(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd", write_statistics=True)


def generate_dataset(cfg: SimulatorConfig, out: Path, overwrite: bool = False) -> dict[str, Any]:
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} exists; pass overwrite=True to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    t0 = time.perf_counter()

    sim = Simulator(cfg)
    fmt = Formatter(sim.pop, cfg.seed)
    _write(fmt.customers(), out / "entities" / "customers.parquet")
    _write(fmt.merchants(), out / "entities" / "merchants.parquet")

    counts: Counter[str] = Counter()
    for day in sim.run():
        part = f"date={day.date.isoformat()}"
        _write(fmt.transactions(day.txns), out / "transactions" / part / "part-0.parquet")
        _write(fmt.labels(day.labels), out / "labels" / part / "part-0.parquet")
        _write(fmt.truth(day.labels), out / "ground_truth" / part / "part-0.parquet")
        counts["transactions"] += len(day.txns)
        counts["labels"] += int(day.labels.reported.sum())
        for code, n in zip(*_value_counts(day.txns.fraud_code), strict=True):
            if code:
                counts[f"fraud.{FRAUD_NAMES[code]}"] += n
        counts["fraud.friendly_fraud"] += int((~day.labels.true_fraud).sum())
        log.debug("day_written", day=day.day, txns=len(day.txns))

    files = sorted(p for p in out.rglob("*.parquet"))
    file_hashes = {str(p.relative_to(out)): _sha256(p) for p in files}
    config_json = cfg.model_dump(mode="json")
    fingerprint = hashlib.sha256(
        json.dumps({"config": config_json, "files": file_hashes}, sort_keys=True).encode()
    ).hexdigest()
    true_fraud = sum(v for k, v in counts.items() if k.startswith("fraud.") and "friendly" not in k)

    manifest: dict[str, Any] = {
        "dataset": cfg.name,
        "fingerprint": fingerprint,
        "riskpulse_version": __version__,
        "git_sha": _git_sha(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "generation_seconds": round(time.perf_counter() - t0, 2),
        "seed": cfg.seed,
        "config": config_json,
        "counts": dict(sorted(counts.items())),
        "fraud_rate": round(true_fraud / max(1, counts["transactions"]), 6),
        "files": file_hashes,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info(
        "dataset_generated",
        path=str(out),
        transactions=counts["transactions"],
        fraud_rate=manifest["fraud_rate"],
        seconds=manifest["generation_seconds"],
        fingerprint=fingerprint[:16],
    )
    return manifest


def _value_counts(arr: NDArray[np.int8]) -> tuple[list[int], list[int]]:
    vals, cnts = np.unique(arr, return_counts=True)
    return [int(v) for v in vals], [int(c) for c in cnts]


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads((path / MANIFEST).read_text(encoding="utf-8"))  # type: ignore[no-any-return]
