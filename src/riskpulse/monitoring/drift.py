"""Distribution drift against a frozen reference (ADR-0021).

A **reference profile** is fitted once, at training time, on the window the decision
thresholds were set on (the validation window). It holds, per feature and for the model
score, bin edges and the reference share of each bin, plus the decision policy's flag rates
on that window. The profile is stored in the model card, so serving compares live traffic
with exactly the data the model was judged on, and never refits its own reference.

Drift is measured with the **population stability index**,
``PSI = sum_i (c_i - r_i) * ln(c_i / r_i)``, over the frozen bins. Shares are floored at
``EPS`` so empty bins stay finite. The conventional reading, adopted as the alerting policy,
is PSI < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant. Offline reports add the
two-sample Kolmogorov-Smirnov statistic on raw values.

Binning:

* numeric: up to ``N_BINS`` quantile bins of the reference (duplicate edges merged, so a
  point mass such as "no history" gets its own bin) plus one bin for NaN;
* binary: {0, 1};
* categorical: the ``TOP_K`` most frequent reference values, plus one bin for any other
  value (an unseen category counts as drift).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from riskpulse.features.spec import FEATURE_SPEC_VERSION, FEATURES, Kind

EPS = 1e-4
N_BINS = 10
TOP_K = 20
PSI_MODERATE = 0.1
PSI_SIGNIFICANT = 0.25
DAYS_PER_WEEK = 7
PROFILE_VERSION = 1

BinKind = Kind | Literal["score"]


@dataclass(frozen=True, slots=True)
class Binning:
    name: str
    kind: BinKind
    edges: tuple[float, ...] = ()  # numeric/score: ascending, unique cut points
    categories: tuple[float, ...] = ()  # categorical: the reference's top values
    ref: tuple[float, ...] = ()  # reference share per bin; sums to 1

    @property
    def n_bins(self) -> int:
        if self.kind == "binary":
            return 2
        if self.kind == "categorical":
            return len(self.categories) + 1
        return len(self.edges) + 2  # len(edges) + 1 value bins, then NaN

    def assign(self, x: NDArray[Any]) -> NDArray[np.int64]:
        """Bin index of every value."""
        v = np.asarray(x, dtype=np.float64)
        if self.kind == "binary":
            return (v > 0.5).astype(np.int64)
        if self.kind == "categorical":
            other = len(self.categories)
            if not other:
                return np.zeros(v.shape, dtype=np.int64)
            cats = np.asarray(self.categories, dtype=np.float64)
            order = np.argsort(cats)
            pos = np.minimum(np.searchsorted(cats[order], v), other - 1)
            return np.where(cats[order][pos] == v, order[pos], other).astype(np.int64)
        # Bin i holds (edges[i-1], edges[i]]: searchsorted "left" puts a value equal to an
        # edge in the bin that edge closes, so a point mass at an edge stays in one bin.
        out = np.searchsorted(np.asarray(self.edges, dtype=np.float64), v, side="left")
        out = out.astype(np.int64)
        out[np.isnan(v)] = self.n_bins - 1
        return out

    def shares(self, x: NDArray[Any]) -> NDArray[np.float64]:
        counts = np.bincount(self.assign(x), minlength=self.n_bins).astype(np.float64)
        total = counts.sum()
        return counts / total if total else counts

    def psi(self, shares: NDArray[np.float64]) -> float:
        return psi(np.asarray(self.ref, dtype=np.float64), shares)


def psi(ref: NDArray[np.float64], cur: NDArray[np.float64], eps: float = EPS) -> float:
    r = np.maximum(ref, eps)
    c = np.maximum(cur, eps)
    return float(np.sum((c - r) * np.log(c / r)))


def severity(value: float) -> str:
    if value > PSI_SIGNIFICANT:
        return "significant"
    if value > PSI_MODERATE:
        return "moderate"
    return "stable"


def fit_binning(name: str, kind: BinKind, x: NDArray[Any]) -> Binning:
    v = np.asarray(x, dtype=np.float64)
    if kind == "binary":
        b = Binning(name, kind)
    elif kind == "categorical":
        vals, counts = np.unique(v[~np.isnan(v)], return_counts=True)
        top = vals[np.argsort(-counts, kind="stable")[:TOP_K]]
        b = Binning(name, kind, categories=tuple(float(c) for c in top))
    else:
        b = Binning(name, kind, edges=_numeric_edges(v))
    ref = tuple(float(s) for s in b.shares(v))
    return Binning(b.name, b.kind, b.edges, b.categories, ref)


def _numeric_edges(v: NDArray[np.float64]) -> tuple[float, ...]:
    """Quantile cut points, with every point mass in a bin of its own.

    Bins are ``(e[i-1], e[i]]``. Quantiles of a distribution with a large point mass
    collapse onto it, which would merge the mass with everything below it: a capped count
    at its cap for 98% of rows would then hide any shift below the cap. Adding the next
    float below each point-mass edge separates ``x < e`` from ``x == e``.
    """
    finite = v[np.isfinite(v)]
    if not finite.size:
        return ()
    qs = np.unique(np.quantile(finite, np.arange(1, N_BINS) / N_BINS, method="higher"))
    edges = set(qs.tolist())
    for e in qs:
        if np.mean(finite == e) >= 1.0 / N_BINS:
            edges.add(float(np.nextafter(e, -np.inf)))
    return tuple(sorted(edges))


@dataclass(frozen=True, slots=True)
class ReferenceProfile:
    """The frozen reference a model is monitored against (stored in its model card)."""

    window: str
    rows: int
    feature_spec_version: str
    features: tuple[Binning, ...]
    score: Binning | None = None
    # Share of reference rows the decision policy flags, by level ("review" means review
    # or decline). Serving alerts when the live share departs from it (ADR-0021).
    flag_rates: Mapping[str, float] = field(default_factory=dict)
    version: int = PROFILE_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["flag_rates"] = dict(self.flag_rates)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ReferenceProfile:
        if int(d.get("version", 0)) != PROFILE_VERSION:
            raise ValueError(f"unsupported reference profile version {d.get('version')}")

        def b(x: Mapping[str, Any]) -> Binning:
            return Binning(
                x["name"], x["kind"], tuple(x["edges"]), tuple(x["categories"]), tuple(x["ref"])
            )

        return cls(
            window=d["window"],
            rows=int(d["rows"]),
            feature_spec_version=d["feature_spec_version"],
            features=tuple(b(x) for x in d["features"]),
            score=b(d["score"]) if d.get("score") else None,
            flag_rates=dict(d.get("flag_rates", {})),
        )


def build_profile(
    X: NDArray[np.float32],
    *,
    window: str,
    feature_spec_version: str,
    scores: NDArray[np.float64] | None = None,
    decisions: NDArray[Any] | None = None,
    review_code: int | None = None,
    decline_code: int | None = None,
) -> ReferenceProfile:
    if X.shape[1] != len(FEATURES):
        raise ValueError(f"expected {len(FEATURES)} feature columns, got {X.shape[1]}")
    feats = tuple(fit_binning(f.name, f.kind, X[:, j]) for j, f in enumerate(FEATURES))
    score = fit_binning("score", "score", scores) if scores is not None else None
    rates: dict[str, float] = {}
    if decisions is not None and review_code is not None and decline_code is not None:
        d = np.asarray(decisions)
        rates = {
            "review": float(np.mean(d >= review_code)),
            "decline": float(np.mean(d >= decline_code)),
        }
    return ReferenceProfile(window, int(X.shape[0]), feature_spec_version, feats, score, rates)


def feature_psi(profile: ReferenceProfile, X: NDArray[Any]) -> dict[str, float]:
    return {b.name: b.psi(b.shares(X[:, j])) for j, b in enumerate(profile.features)}


def ks_statistic(a: NDArray[Any], b: NDArray[Any]) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (sup |F_a - F_b|) on finite values."""
    a = np.sort(np.asarray(a, dtype=np.float64)[np.isfinite(a)])
    b = np.sort(np.asarray(b, dtype=np.float64)[np.isfinite(b)])
    if not a.size or not b.size:
        return float("nan")
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / a.size
    fb = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def drift_rows(
    profile: ReferenceProfile,
    reference: NDArray[Any],
    windows: Sequence[tuple[str, NDArray[Any]]],
    *,
    ks_sample: int = 100_000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """One row per (window, feature): PSI, severity, KS against the reference rows."""
    rng = np.random.default_rng(seed)

    def sample(m: NDArray[Any]) -> NDArray[Any]:
        if len(m) <= ks_sample:
            return m
        return m[np.sort(rng.choice(len(m), ks_sample, replace=False))]

    ref_s = sample(reference)
    out: list[dict[str, Any]] = []
    for label, X in windows:
        cur_s = sample(X)
        for j, b in enumerate(profile.features):
            value = b.psi(b.shares(X[:, j]))
            out.append(
                {
                    "window": label,
                    "feature": b.name,
                    "psi": round(value, 5),
                    "severity": severity(value),
                    "ks": round(ks_statistic(ref_s[:, j], cur_s[:, j]), 5),
                    "rows": len(X),
                    "mean": round(float(np.mean(X[:, j])), 5) if len(X) else math.nan,
                }
            )
    return out


# Calendar features are periodic by construction: over a window shorter than their period
# (a day, a week) their PSI measures the window, not drift. Online windows are not aligned
# to whole periods, so these are judged offline over whole weeks only (ADR-0021).
CALENDAR_FEATURES = frozenset({"hour_sin", "hour_cos", "dow_sin", "dow_cos"})
FLAG_LEVELS = ("review", "decline")


class DriftWindow:
    """PSI over the last ``size`` monitored rows, against a frozen profile.

    A ring buffer keeps each row's bin per monitored column, so the counts of a sliding
    window are updated in O(rows x columns) per call, with no re-binning of old rows.
    """

    def __init__(self, profile: ReferenceProfile, size: int = 50_000) -> None:
        if size < 1:
            raise ValueError("window size must be positive")
        self.profile = profile
        self.size = size
        self.cols = [j for j, b in enumerate(profile.features) if b.name not in CALENDAR_FEATURES]
        self.binnings = [profile.features[j] for j in self.cols]
        if profile.score is not None:
            self.binnings.append(profile.score)
        width = max(b.n_bins for b in self.binnings)
        # Column k's bin i is counted at k * width + i, so one bincount updates every column.
        self._offsets = (np.arange(len(self.binnings)) * width).astype(np.int64)
        self.ring = np.zeros((size, len(self.binnings)), dtype=np.int16)
        self.flags = np.zeros((size, len(FLAG_LEVELS)), dtype=np.int8)
        self.counts = np.zeros((len(self.binnings), width), dtype=np.int64)
        self.flag_counts = np.zeros(len(FLAG_LEVELS), dtype=np.int64)
        self.pos = 0
        self.filled = 0

    def add(
        self, X: NDArray[Any], scores: NDArray[Any], review: NDArray[Any], decline: NDArray[Any]
    ) -> None:
        """Rows of features, their scores, and whether each was flagged at each level."""
        n = len(X)
        if n == 0:
            return
        if n > self.size:  # only the newest rows can stay in the window
            X, scores, review, decline = (
                X[-self.size :],
                scores[-self.size :],
                review[-self.size :],
                decline[-self.size :],
            )
            n = self.size
        cols = [self.profile.features[j].assign(X[:, j]) for j in self.cols]
        if self.profile.score is not None:
            cols.append(self.profile.score.assign(scores))
        idx = np.column_stack(cols).astype(np.int16)
        flags = np.column_stack([review, decline]).astype(np.int8)
        positions = (self.pos + np.arange(n)) % self.size
        occupied = positions < self.filled  # rows being overwritten leave the window
        size = self.counts.size
        flat = self.counts.reshape(-1)  # a view: updates land in self.counts
        if occupied.any():
            old = self.ring[positions[occupied]]
            flat -= np.bincount((old + self._offsets).ravel(), minlength=size)
            self.flag_counts -= self.flags[positions[occupied]].sum(axis=0)
        self.ring[positions] = idx
        self.flags[positions] = flags
        flat += np.bincount((idx + self._offsets).ravel(), minlength=size)
        self.flag_counts += flags.sum(axis=0)
        self.pos = int((self.pos + n) % self.size)
        self.filled = min(self.size, self.filled + n)

    def psi(self) -> dict[str, float]:
        if not self.filled:
            return {}
        out = {}
        for k, b in enumerate(self.binnings):
            shares = self.counts[k, : b.n_bins] / self.filled
            out[b.name] = b.psi(shares)
        return out

    def flag_rates(self) -> dict[str, float]:
        if not self.filled:
            return {}
        return {lvl: float(self.flag_counts[i] / self.filled) for i, lvl in enumerate(FLAG_LEVELS)}


def offline_report(
    features_dir: Path,
    windows: Sequence[tuple[int, int]],
    *,
    reference_days: tuple[int, int] | None = None,
    profile: ReferenceProfile | None = None,
) -> dict[str, Any]:
    """Feature drift of each day window of a backfill against a reference.

    The reference is either a bundle's stored profile or one fitted here on
    ``reference_days``. Only the days named are read: callers decide which days are safe to
    look at (a burned test window is not; ADR-0010), and the report records them.
    """
    from riskpulse.ml.data import load_split  # noqa: PLC0415 -- keeps the scorer import light

    cutoff = 2**62  # labels are not read; no maturity cut-off applies
    ref_X = None
    if reference_days is not None:
        if profile is not None:
            raise ValueError("give exactly one of profile and reference_days")
        ref_X = load_split(features_dir, "reference", reference_days, cutoff).X
        profile = build_profile(
            ref_X,
            window=f"days {reference_days[0]}-{reference_days[1]}",
            feature_spec_version=FEATURE_SPEC_VERSION,
        )
    elif profile is None:
        raise ValueError("give exactly one of profile and reference_days")
    if profile.feature_spec_version != FEATURE_SPEC_VERSION:
        raise ValueError(
            f"profile is for feature spec {profile.feature_spec_version}, "
            f"this backfill is {FEATURE_SPEC_VERSION}"
        )
    loaded = [
        (f"days {a}-{b}", load_split(features_dir, "w", (a, b), cutoff).X) for a, b in windows
    ]
    if ref_X is None:  # a stored profile has no rows for KS; use the first window's
        ref_X = loaded[0][1] if loaded else np.zeros((0, len(FEATURES)), np.float32)
    rows = drift_rows(profile, ref_X, loaded)
    # Over windows shorter than a week, calendar features measure the window, not drift.
    skip = CALENDAR_FEATURES if any(b - a < DAYS_PER_WEEK for a, b in windows) else frozenset()
    worst: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["feature"] in skip:
            continue
        if r["feature"] not in worst or r["psi"] > worst[r["feature"]]["psi"]:
            worst[r["feature"]] = r
    flagged = sorted(
        (r for r in worst.values() if r["severity"] != "stable"), key=lambda r: -r["psi"]
    )
    return {
        "features_dir": str(features_dir),
        "feature_spec_version": profile.feature_spec_version,
        "reference": profile.window,
        "reference_rows": profile.rows,
        "windows_read": [list(w) for w in windows],
        "thresholds": {"moderate": PSI_MODERATE, "significant": PSI_SIGNIFICANT},
        "flagged": [
            {k: r[k] for k in ("feature", "window", "psi", "severity", "ks")} for r in flagged
        ],
        "rows": rows,
    }
