"""Temporal splits with label maturity: what a model trained on a given day could know.

A fraud label is not known when the transaction happens. It arrives with the chargeback,
days or weeks later, and sometimes never. A random train/test split, or a temporal split
that trains on *eventual* labels, both use information that did not exist at training time
and overstate production performance. Here every split is defined by a **label cutoff**
``C``: the moment the model is trained (ADR-0010).

::

    day:  0 ......... 7 ............... 28 ........ 35 ........ 42 ................ 56
          | burn-in   | train            | valid     | gap       | test              |
                                                                 ^ C (train time)

* **burn-in**: feature state warms up (7-day windows, card history). These rows are not
  used, because their history features are truncated by the dataset start, not by reality.
* **train / valid** labels are those with ``label_ts < C``. Late-reported fraud in these
  windows counts as legitimate, exactly as it would in a real retrain. Maturity (the share
  of eventual labels already known) is reported per split.
* **gap**: transactions in the week before ``C`` have mostly unreported fraud. Training on
  them would teach the model that recent fraud looks legitimate. Excluded.
* **test** is after ``C``, scored against labels that eventually arrive (``y_eventual``)
  and against simulator ground truth (``y_true``).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from riskpulse.features.backfill import DAY_MS, FEATURES_FILE, load_features_manifest
from riskpulse.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    train_days: tuple[int, int] = (7, 28)  # [start, end)
    valid_days: tuple[int, int] = (28, 35)
    test_days: tuple[int, int] = (42, 56)
    label_cutoff_day: int = 42
    # Policy v3's threshold-stability window (ADR-0020 §2): selection data, after validation.
    stability_days: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        a, b, c = self.train_days, self.valid_days, self.test_days
        if not (a[0] < a[1] <= b[0] < b[1] <= self.label_cutoff_day <= c[0] < c[1]):
            raise ValueError(f"splits must be ordered and the cutoff precede test: {self}")
        st = self.stability_days
        if st is not None and not (b[1] <= st[0] < st[1] <= self.label_cutoff_day):
            raise ValueError(f"the stability window must lie between validation and cutoff: {self}")

    @classmethod
    def policy_v3(cls) -> TemporalSplit:
        """ADR-0020 §3: stability window a week after validation, labels mature a week."""
        return cls(
            train_days=(7, 35),
            valid_days=(35, 42),
            test_days=(63, 77),
            label_cutoff_day=63,
            stability_days=(49, 56),
        )


@dataclass(slots=True)
class SplitData:
    name: str
    X: NDArray[np.float32]
    y_asof: NDArray[np.int8]  # label known before the cutoff (training target)
    y_eventual: NDArray[np.int8]  # label ever reported (operational evaluation target)
    y_true: NDArray[np.int8]  # simulator ground truth (diagnostic only)
    weight: NDArray[np.float64]  # inverse sampling probability
    ts_ms: NDArray[np.int64]
    day: NDArray[np.int16]
    amount_cents: NDArray[np.int64]
    card: NDArray[np.int64]  # dense card codes for cluster bootstrap
    fraud_type: NDArray[np.object_]
    # When the label arrived; NEVER_LABELLED if it never did (ADR-0025 label-maturity audit).
    label_ts_ms: NDArray[np.int64]

    @property
    def n(self) -> int:
        return len(self.y_asof)

    def maturity(self) -> float:
        """Share of eventually reported labels already known at the cutoff."""
        ev = int(self.y_eventual.sum())
        return float(self.y_asof.sum() / ev) if ev else float("nan")

    def subset(self, mask: NDArray[np.bool_]) -> SplitData:
        """The rows where ``mask`` is true (every per-row array filtered alike)."""
        kw: dict[str, Any] = {f.name: getattr(self, f.name) for f in fields(self)}
        for k, v in kw.items():
            if isinstance(v, np.ndarray):
                kw[k] = v[mask]
        return SplitData(**kw)

    def summary(self) -> dict[str, Any]:
        return {
            "rows": self.n,
            "days": [int(self.day.min()), int(self.day.max())] if self.n else None,
            "pos_asof": int(self.y_asof.sum()),
            "pos_eventual": int(self.y_eventual.sum()),
            "pos_true": int(self.y_true.sum()),
            "label_maturity": round(self.maturity(), 4),
            "prevalence_eventual": round(float(self.y_eventual.mean()), 6) if self.n else None,
        }


_COLUMNS = [
    "card_id", "event_ts_ms", "day", "amount_cents", "is_true_fraud", "fraud_type",
    "label_ts_ms", *FEATURE_NAMES,
]  # fmt: skip


NEVER_LABELLED = np.iinfo(np.int64).max


def start_ms_of(features_dir: Path) -> int:
    t = pq.read_table(features_dir / FEATURES_FILE, columns=["event_ts_ms", "day"]).slice(0, 1)
    ts, day = int(t["event_ts_ms"][0].as_py()), int(t["day"][0].as_py())
    return ((ts - day * DAY_MS) // DAY_MS) * DAY_MS  # datasets start at 00:00 UTC


def check_spec(features_dir: Path) -> None:
    """Refuse a backfill built under another feature spec.

    Columns are read by name, so an older backfill would otherwise load as the current
    spec's features minus whatever was removed, mislabelled and silently wrong.
    """
    built = load_features_manifest(features_dir)["feature_spec_version"]
    if built != FEATURE_SPEC_VERSION:
        raise ValueError(
            f"{features_dir} was built with feature spec {built}, the code is "
            f"{FEATURE_SPEC_VERSION}: re-run the backfill"
        )


def load_split(
    features_dir: Path,
    name: str,
    days: tuple[int, int],
    cutoff_ms: int,
    *,
    neg_sample_rate: float = 1.0,
    seed: int = 0,
) -> SplitData:
    """Load one window, optionally keeping only ``neg_sample_rate`` of training negatives.

    Sampling is on the *training* target (``y_asof``) and weights are ``1/rate``, so the
    weighted loss is an unbiased estimate of the loss on the full window. Sampling uses
    a seeded RNG over rows in canonical order, so it is reproducible.
    """
    check_spec(features_dir)
    # Read and sample one day at a time (one row group each), so peak memory is a day of
    # rows plus the sampled result rather than the whole window.
    rng = np.random.default_rng(seed)
    pieces: list[pa.Table] = []
    asof_parts: list[NDArray[np.int8]] = []
    ev_parts: list[NDArray[np.int8]] = []
    w_parts: list[NDArray[np.float64]] = []
    for d in range(days[0], days[1]):
        day_t = pq.read_table(
            features_dir / FEATURES_FILE, filters=[("day", "=", d)], columns=_COLUMNS
        )
        label_ts = day_t.column("label_ts_ms")
        ev = pc.is_valid(label_ts).to_numpy(zero_copy_only=False).astype(np.int8)
        asof = pc.and_kleene(pc.is_valid(label_ts), pc.less(label_ts, pa.scalar(cutoff_ms)))
        y = pc.fill_null(asof, False).to_numpy(zero_copy_only=False).astype(np.int8)
        w = np.ones(day_t.num_rows, dtype=np.float64)
        if neg_sample_rate < 1.0:
            neg = y == 0
            keep = ~neg | (rng.random(day_t.num_rows) < neg_sample_rate)
            w[neg] = 1.0 / neg_sample_rate
            idx = np.flatnonzero(keep)
            day_t, y, ev, w = day_t.take(pa.array(idx)), y[idx], ev[idx], w[idx]
        pieces.append(day_t)
        asof_parts.append(y)
        ev_parts.append(ev)
        w_parts.append(w)
    t = (
        pa.concat_tables(pieces)
        if pieces
        else pq.read_table(features_dir / FEATURES_FILE, columns=_COLUMNS).slice(0, 0)
    )
    y_asof = np.concatenate(asof_parts) if asof_parts else np.zeros(0, np.int8)
    y_eventual = np.concatenate(ev_parts) if ev_parts else np.zeros(0, np.int8)
    weight = np.concatenate(w_parts) if w_parts else np.zeros(0)

    X = np.column_stack(
        [t.column(n).to_numpy().astype(np.float32, copy=False) for n in FEATURE_NAMES]
    )
    card = pc.dictionary_encode(t.column("card_id")).combine_chunks().indices.to_numpy()
    return SplitData(
        name=name,
        X=X,
        y_asof=y_asof,
        y_eventual=y_eventual,
        y_true=t.column("is_true_fraud").to_numpy().astype(np.int8),
        weight=weight,
        ts_ms=t.column("event_ts_ms").to_numpy(),
        day=t.column("day").to_numpy(),
        amount_cents=t.column("amount_cents").to_numpy(),
        card=card.astype(np.int64),
        fraud_type=np.asarray(t.column("fraud_type").to_pylist(), dtype=object),
        label_ts_ms=pc.fill_null(t.column("label_ts_ms"), NEVER_LABELLED)
        .to_numpy(zero_copy_only=False)
        .astype(np.int64),
    )


def load_splits(
    features_dir: Path, split: TemporalSplit, *, neg_sample_rate: float = 1.0, seed: int = 0
) -> dict[str, SplitData]:
    cutoff = start_ms_of(features_dir) + split.label_cutoff_day * DAY_MS
    return {
        "train": load_split(
            features_dir,
            "train",
            split.train_days,
            cutoff,
            neg_sample_rate=neg_sample_rate,
            seed=seed,
        ),
        "valid": load_split(features_dir, "valid", split.valid_days, cutoff),
        "test": load_split(features_dir, "test", split.test_days, cutoff),
        **(
            {"stability": load_split(features_dir, "stability", split.stability_days, cutoff)}
            if split.stability_days is not None
            else {}
        ),
    }
