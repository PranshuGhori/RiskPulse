"""Drift evidence behind feature spec v3 (ADR-0022), reproducible.

Reads the spec-v2 backfill of the default dataset, **days 0-41 only**: days 42-55 are the
burned Phase 2-4 test window and are never opened here. The reference is the validation
window (days 28-34) the v2 thresholds were set on. For every v2 feature, and for the
candidate replacements of the two since-start features, it reports PSI per day and per
week.

    uv run python scripts/drift_spec_v2_evidence.py data/features/default \\
        reports/phase6/drift/spec-v2-default-days0-41.json
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from riskpulse.features.spec import FEATURES
from riskpulse.monitoring.drift import fit_binning, severity

LAST_UNBURNED_DAY = 41
REFERENCE = (28, 35)
DAYS = (0, 3, 7, 10, 14, 21, 27, 35, 38, 41)
WEEKS = ((7, 14), (14, 21), (21, 28), (35, 42))
V2_ONLY = {"card_age_days": "numeric", "card_log_txn_count": "numeric"}

Transform = Callable[[dict[str, NDArray[np.float64]]], NDArray[np.float64]]
CANDIDATES: dict[str, Transform] = {
    "card_age_days (v2)": lambda c: c["card_age_days"],
    "card_log_txn_count (v2)": lambda c: c["card_log_txn_count"],
    "log1p(min(n, 5))": lambda c: np.log1p(np.minimum(np.expm1(c["card_log_txn_count"]), 5)),
    "log1p(min(n, 10))": lambda c: np.log1p(np.minimum(np.expm1(c["card_log_txn_count"]), 10)),
    "min(age_days, 7)": lambda c: np.minimum(c["card_age_days"], 7.0),
    "age_days < 1": lambda c: (c["card_age_days"] < 1).astype(np.float64),
}


def main(features_dir: Path, out: Path) -> None:
    man = json.loads((features_dir / "features_manifest.json").read_text())
    if not man["feature_spec_version"].startswith("2-"):
        sys.exit(f"expected a spec-v2 backfill, got {man['feature_spec_version']}")
    names: list[str] = man["features"]

    def read(lo: int, hi: int) -> dict[str, NDArray[np.float64]]:
        if hi - 1 > LAST_UNBURNED_DAY:
            raise ValueError(f"day {hi - 1} is in the burned test window")
        t = pq.read_table(
            features_dir / "features.parquet",
            columns=names,
            filters=[("day", ">=", lo), ("day", "<", hi)],
        )
        return {n: t.column(n).to_numpy().astype(np.float64) for n in names}

    kinds = {f.name: f.kind for f in FEATURES} | V2_ONLY
    ref = read(*REFERENCE)
    windows = [(f"day {d}", (d, d + 1)) for d in DAYS] + [
        (f"days {a}-{b - 1}", (a, b)) for a, b in WEEKS
    ]
    cols = {label: read(*w) for label, w in windows}
    psi: dict[str, dict[str, float]] = {}
    for n in names:
        b = fit_binning(n, kinds[n], ref[n])
        psi[n] = {label: round(b.psi(b.shares(c[n])), 4) for label, c in cols.items()}
    cand: dict[str, dict[str, float]] = {}
    for label_c, fn in CANDIDATES.items():
        b = fit_binning(label_c, "numeric", fn(ref))
        cand[label_c] = {label: round(b.psi(b.shares(fn(c))), 4) for label, c in cols.items()}
    shares = {
        "share of rows with n < 10": {
            label: round(float(np.mean(np.expm1(c["card_log_txn_count"]) < 9.5)), 4)
            for label, c in cols.items()
        },
        "share of rows with card age < 7 d": {
            label: round(float(np.mean(c["card_age_days"] < 7)), 4) for label, c in cols.items()
        },
    }
    report = {
        "features_dir": str(features_dir),
        "feature_spec_version": man["feature_spec_version"],
        "dataset_fingerprint": man["dataset_fingerprint"],
        "reference_days": list(REFERENCE),
        "days_read": f"0-{LAST_UNBURNED_DAY} (42-55 are the burned test window; not read)",
        "psi": psi,
        "candidates": cand,
        "shares": shares,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", "utf-8")
    labels = [label for label, _ in windows]
    print(f"{'':26s}" + "".join(f"{label:>11s}" for label in labels))
    for n, row in {**psi, **cand}.items():
        steady = [v for k, v in row.items() if k.startswith("days") and k != "days 7-13"]
        if n in cand or max(steady) > 0.1 or n in V2_ONLY:
            sev = severity(max(steady))
            print(f"{n[:26]:26s}" + "".join(f"{row[k]:11.3f}" for k in labels) + f"  {sev}")
    for n, row in shares.items():
        print(f"{n[:26]:26s}" + "".join(f"{row[k]:11.4f}" for k in labels))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
