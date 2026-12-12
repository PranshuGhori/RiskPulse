"""Evaluation metrics for rare-event scoring, with cluster-bootstrap confidence intervals.

Design choices (ADR-0011):

* **PR-AUC is average precision** (step-wise, no interpolation), the same estimator as
  scikit-learn's ``average_precision_score``. It is tie-aware: tied scores form a single
  threshold, so arbitrary ordering among ties cannot inflate it. The bootstrap needs it
  computed hundreds of times, so curves are built once on score-sorted data and each
  replicate only reweights them.
* **Two kinds of FPR metric, never mixed up.** ``recall_at_fpr`` places the threshold
  using the evaluated data itself: a ranking-quality number. :func:`operating_point`
  applies a threshold fixed *beforehand* on validation and reports the FPR and recall that
  are actually realised on test. Only the latter is what a deployment would experience.
* **Calibration** is measured with adaptive-bin ECE (equal-mass bins). At 0.2 %
  prevalence, equal-width bins put nearly every row in the first bin and say nothing.
  Brier, log loss and calibration-in-the-large (predicted vs. observed positives) are
  reported alongside.
* **Uncertainty**: a Poisson bootstrap over *cards*, not rows. Transactions on one card are
  correlated (a fraud incident is a burst on one card), and row resampling would understate
  the variance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
FPR_TARGETS: tuple[float, ...] = (0.001, 0.005, 0.01)
_EPS = 1e-15


@dataclass(frozen=True, slots=True)
class SortedScores:
    """Scores sorted descending, plus the last index of each distinct score (thresholds)."""

    order: NDArray[np.intp]
    thresholds_idx: NDArray[np.intp]
    scores_desc: FloatArray

    @classmethod
    def build(cls, scores: NDArray[Any]) -> SortedScores:
        s = np.asarray(scores, dtype=np.float64)
        order = np.argsort(-s, kind="mergesort")
        sd = s[order]
        distinct = np.flatnonzero(np.diff(sd)) if len(sd) else np.array([], dtype=np.intp)
        idx = np.r_[distinct, len(sd) - 1] if len(sd) else distinct
        return cls(order, idx.astype(np.intp), sd)


def _curves(
    ss: SortedScores, y: NDArray[Any], w: FloatArray | None
) -> tuple[FloatArray, FloatArray]:
    ys = np.asarray(y, dtype=np.float64)[ss.order]
    ws = np.ones_like(ys) if w is None else np.asarray(w, dtype=np.float64)[ss.order]
    tp = np.cumsum(ys * ws)[ss.thresholds_idx]
    fp = np.cumsum((1.0 - ys) * ws)[ss.thresholds_idx]
    return tp, fp


def average_precision(
    y: NDArray[Any], scores: NDArray[Any], w: FloatArray | None = None,
    ss: SortedScores | None = None,
) -> float:  # fmt: skip
    ss = ss or SortedScores.build(scores)
    tp, fp = _curves(ss, y, w)
    if len(tp) == 0 or tp[-1] <= 0:
        return float("nan")
    precision = tp / np.maximum(tp + fp, _EPS)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(y: NDArray[Any], scores: NDArray[Any], w: FloatArray | None = None,
            ss: SortedScores | None = None) -> float:  # fmt: skip
    ss = ss or SortedScores.build(scores)
    tp, fp = _curves(ss, y, w)
    if len(tp) == 0 or tp[-1] <= 0 or fp[-1] <= 0:
        return float("nan")
    tpr = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    return float(np.trapezoid(tpr, fpr))


def recall_at_fpr(
    y: NDArray[Any], scores: NDArray[Any], target: float, w: FloatArray | None = None,
    ss: SortedScores | None = None,
) -> float:  # fmt: skip
    """Best recall with FPR <= target, threshold chosen on this same data (ranking metric)."""
    ss = ss or SortedScores.build(scores)
    tp, fp = _curves(ss, y, w)
    if len(tp) == 0 or tp[-1] <= 0 or fp[-1] <= 0:
        return float("nan")
    ok = fp / fp[-1] <= target
    return float(tp[ok][-1] / tp[-1]) if ok.any() else 0.0


def threshold_for_fpr(y: NDArray[Any], scores: NDArray[Any], target: float) -> float:
    """Smallest threshold ``thr`` such that ``mean(score > thr | negative) <= target``."""
    neg = np.sort(np.asarray(scores, dtype=np.float64)[np.asarray(y) == 0])[::-1]
    if len(neg) == 0:
        return float("inf")
    k = int(np.floor(target * len(neg)))
    return float(neg[min(k, len(neg) - 1)])


def max_margin_threshold(threshold: float, values: NDArray[Any]) -> float:
    """ADR-0028 V4-3: move a threshold off the calibrated value it was picked from.

    ``threshold_for_fpr`` returns a score that occurs in ``values``; with ties (isotonic
    plateaus) every tied row sits exactly on the threshold. Any threshold in
    ``[threshold, next)`` makes the same decisions on ``values``, where ``next`` is the
    smallest value above it. This returns the midpoint of that interval in logit space, the
    one farthest from both. Unchanged when nothing lies above.
    """
    v = np.asarray(values, dtype=np.float64)
    above = v[v > threshold]
    if not np.isfinite(threshold) or len(above) == 0:
        return float(threshold)
    nxt = float(above.min())
    eps = 1e-15
    lo, hi = (min(max(x, eps), 1 - eps) for x in (threshold, nxt))
    mid = (np.log(lo / (1 - lo)) + np.log(hi / (1 - hi))) / 2
    out = float(1.0 / (1.0 + np.exp(-mid)))
    if not threshold < out < nxt:  # degenerate spacing: keep the validated threshold
        return float(threshold)
    return out


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    target_fpr: float
    threshold: float
    fpr: float
    recall: float
    precision: float
    alerts_per_10k: float
    amount_recall: float

    def as_dict(self) -> dict[str, float]:
        return {k: round(getattr(self, k), 6) for k in self.__slots__}


def operating_point(
    y: NDArray[Any], scores: NDArray[Any], threshold: float, target_fpr: float,
    amount: NDArray[Any] | None = None,
) -> OperatingPoint:  # fmt: skip
    """Realised metrics of a threshold fixed in advance (``score > threshold`` alerts)."""
    yb = np.asarray(y).astype(bool)
    alert = np.asarray(scores, dtype=np.float64) > threshold
    n_pos, n_neg = int(yb.sum()), int((~yb).sum())
    tp = int((alert & yb).sum())
    fp = int((alert & ~yb).sum())
    amt = np.ones(len(yb)) if amount is None else np.asarray(amount, dtype=np.float64)
    pos_amt = float(amt[yb].sum())
    return OperatingPoint(
        target_fpr=target_fpr,
        threshold=threshold,
        fpr=fp / n_neg if n_neg else float("nan"),
        recall=tp / n_pos if n_pos else float("nan"),
        precision=tp / (tp + fp) if tp + fp else float("nan"),
        alerts_per_10k=1e4 * (tp + fp) / len(yb) if len(yb) else float("nan"),
        amount_recall=float(amt[alert & yb].sum()) / pos_amt if pos_amt else float("nan"),
    )


def calibration(y: NDArray[Any], p: NDArray[Any], n_bins: int = 20) -> dict[str, Any]:
    """Brier, log loss, adaptive ECE, calibration-in-the-large and a reliability table."""
    yf = np.asarray(y, dtype=np.float64)
    pf = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1 - _EPS)
    order = np.argsort(pf, kind="mergesort")
    bins = np.array_split(order, n_bins)
    rows = []
    ece = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        mp, my = float(pf[b].mean()), float(yf[b].mean())
        ece += len(b) / len(pf) * abs(mp - my)
        rows.append({"n": len(b), "mean_pred": mp, "frac_pos": my})
    return {
        "brier": float(np.mean((pf - yf) ** 2)),
        "log_loss": float(-np.mean(yf * np.log(pf) + (1 - yf) * np.log(1 - pf))),
        "ece_adaptive": ece,
        "expected_positives": float(pf.sum()),
        "observed_positives": float(yf.sum()),
        "reliability": rows,
    }


def precision_at_k(y: NDArray[Any], scores: NDArray[Any], k: int) -> float:
    if k <= 0 or len(y) == 0:
        return float("nan")
    top = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")[:k]
    return float(np.asarray(y)[top].mean())


def _from_curves(tp: FloatArray, fp: FloatArray) -> dict[str, float]:
    nan = float("nan")
    out: dict[str, float] = {"pr_auc": nan, "roc_auc": nan}
    out.update({f"recall_at_fpr_{t:g}": nan for t in FPR_TARGETS})
    if len(tp) == 0 or tp[-1] <= 0:
        return out
    recall = tp / tp[-1]
    precision = tp / np.maximum(tp + fp, _EPS)
    out["pr_auc"] = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    if fp[-1] > 0:
        fpr = fp / fp[-1]
        out["roc_auc"] = float(np.trapezoid(np.r_[0.0, recall], np.r_[0.0, fpr]))
        for t in FPR_TARGETS:
            ok = fpr <= t
            out[f"recall_at_fpr_{t:g}"] = float(recall[ok][-1]) if ok.any() else 0.0
    return out


def ranking_metrics(
    y: NDArray[Any], scores: NDArray[Any], w: FloatArray | None = None,
    ss: SortedScores | None = None,
) -> dict[str, float]:  # fmt: skip
    """PR-AUC, ROC-AUC and recall at each FPR target, from a single pass over the curve."""
    ss = ss or SortedScores.build(scores)
    return _from_curves(*_curves(ss, y, w))


def cluster_bootstrap(
    y: NDArray[Any],
    scores: NDArray[Any],
    clusters: NDArray[Any],
    *,
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Point estimate and percentile CI per ranking metric, resampling clusters (cards).

    Poisson(1) weights per cluster approximate the multinomial bootstrap. The approximation
    is excellent with tens of thousands of clusters, and it reuses one sorted curve.
    """
    ss = SortedScores.build(scores)
    codes = np.unique(np.asarray(clusters), return_inverse=True)[1]
    n_clusters = int(codes.max()) + 1 if len(codes) else 0
    rng = np.random.default_rng(seed)
    point = ranking_metrics(y, scores, ss=ss)
    # Sort once; each replicate is then two weighted cumulative sums.
    ys = np.asarray(y, dtype=np.float64)[ss.order]
    codes_sorted = codes[ss.order]
    idx = ss.thresholds_idx
    reps: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_boot):
        ws = rng.poisson(1.0, n_clusters).astype(np.float64)[codes_sorted]
        tp = np.cumsum(ys * ws)[idx]
        fp = np.cumsum((1.0 - ys) * ws)[idx]
        for k, v in _from_curves(tp, fp).items():
            reps[k].append(v)
    out = {}
    for k, v in point.items():
        arr = np.asarray(reps[k])
        arr = arr[~np.isnan(arr)]
        lo, hi = np.quantile(arr, [alpha / 2, 1 - alpha / 2]) if len(arr) else (np.nan, np.nan)
        out[k] = {"value": v, "ci_low": float(lo), "ci_high": float(hi)}
    return out
