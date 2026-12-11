"""Post-hoc probability calibration, chosen by temporal cross-fitting (ADR-0012).

Why calibrate? Downstream consumers threshold on probabilities and sum them (expected
fraud losses, alert budgets). Models trained on downsampled negatives, class-weighted,
or with non-probabilistic scores (rules, isolation forest) do not produce calibrated
probabilities. Even a well-specified model drifts between the training window and now.

The calibrator is fitted on the *validation* window, which is later than training. The
method (none / Platt / isotonic) is chosen by **temporal cross-fitting** within validation:
fit on the first half, score log loss on the second, then swap. The fit always comes from
a different period than the evaluation, as it will in production. Isotonic is flexible but
needs positives; at fraud prevalence a week of validation may hold only a few hundred, so
Platt often wins. The cross-fit decides empirically rather than by convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

Method = Literal["none", "platt", "isotonic"]
METHODS: tuple[Method, ...] = ("none", "platt", "isotonic")
_EPS = 1e-6


def _logit(p: NDArray[Any]) -> NDArray[np.float64]:
    q = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1 - _EPS)
    out: NDArray[np.float64] = np.log(q / (1 - q))
    return out


def _is_probability(s: NDArray[Any]) -> bool:
    s = np.asarray(s)
    return bool(len(s)) and float(s.min()) >= 0.0 and float(s.max()) <= 1.0


@dataclass
class Calibrator:
    method: Method
    _model: Any = field(default=None, repr=False)
    _transform_logit: bool = True

    def fit(self, scores: NDArray[Any], y: NDArray[Any]) -> Calibrator:
        y = np.asarray(y).astype(np.int8)
        self._transform_logit = _is_probability(scores)
        if self.method == "platt":
            z = self._z(scores).reshape(-1, 1)
            self._model = LogisticRegression(alpha=0.0, max_iter=1000).fit(z, y)  # unpenalised
        elif self.method == "isotonic":
            self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
                np.asarray(scores, dtype=np.float64), y
            )
        return self

    def _z(self, scores: NDArray[Any]) -> NDArray[np.float64]:
        s = np.asarray(scores, dtype=np.float64)
        return _logit(s) if self._transform_logit else s

    def predict(self, scores: NDArray[Any]) -> NDArray[np.float64]:
        s = np.asarray(scores, dtype=np.float64)
        if self.method == "none":
            if not _is_probability(s):
                raise ValueError("uncalibrated scores are not probabilities")
            return s
        if self.method == "platt":
            out: NDArray[np.float64] = self._model.predict_proba(self._z(s).reshape(-1, 1))[:, 1]
            return out
        iso: NDArray[np.float64] = self._model.predict(s)
        return np.clip(iso, _EPS, 1 - _EPS)


def _log_loss(y: NDArray[Any], p: NDArray[Any]) -> float:
    yf = np.asarray(y, dtype=np.float64)
    pf = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1 - _EPS)
    return float(-np.mean(yf * np.log(pf) + (1 - yf) * np.log(1 - pf)))


def select_calibrator(
    scores: NDArray[Any], y: NDArray[Any], time_key: NDArray[Any]
) -> tuple[Calibrator, dict[str, float]]:
    """Pick the method with the lowest 2-fold *temporal* cross-fit log loss; refit on all.

    ``time_key`` orders the rows (event time). Folds are the earlier and the later half.
    """
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y).astype(np.int8)
    if yv.min(initial=1) == yv.max(initial=0):
        raise ValueError(
            "calibration window has a single class (no matured positives before the label "
            "cutoff?): widen the validation window or move the cutoff later"
        )
    order = np.argsort(np.asarray(time_key), kind="mergesort")
    half = len(order) // 2
    folds = (order[:half], order[half:])
    results: dict[str, float] = {}
    for m in METHODS:
        if m == "none" and not _is_probability(s):
            continue
        losses = []
        for a, b in (folds, folds[::-1]):
            if yv[a].sum() == 0:
                continue
            cal = Calibrator(m).fit(s[a], yv[a])
            losses.append(_log_loss(yv[b], cal.predict(s[b])))
        if losses:
            results[m] = float(np.mean(losses))
    best: Method = "platt"
    for m in METHODS:
        if m in results and results[m] < results.get(best, float("inf")):
            best = m
    return Calibrator(best).fit(s, yv), results
