"""Stacked ensemble: logistic regression over base-model scores (ADR-0018 §3).

The stacker sees one transformed score per base model:

* probability models (``hgb``, ``mlp``): ``logit(p)``, so a linear stacker combines evidence
  additively, as log-odds do;
* the autoencoder: ``log(reconstruction error)``, which is heavy-tailed on the raw scale.

The deployed stacker is fit on the validation window. To compare it fairly with single
models, :func:`crossfit_ensemble` produces out-of-fold scores: the stacker *and* its
calibrator are fit on one temporal half of validation and predict the other, so the
ensemble is never judged on rows that shaped its weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from riskpulse.features.spec import FEATURE_NAMES
from riskpulse.ml.calibration import Calibrator, Method
from riskpulse.ml.promotion import temporal_halves

Array = NDArray[Any]
_EPS = 1e-7
_AE_EPS = 1e-6


def _make_stacker() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))])


def transform_score(score: Array, produces_probability: bool) -> NDArray[np.float64]:
    s = np.asarray(score, dtype=np.float64)
    if produces_probability:
        p = np.clip(s, _EPS, 1 - _EPS)
        out: NDArray[np.float64] = np.log(p / (1 - p))
        return out
    return np.log(np.maximum(s, 0.0) + _AE_EPS)


@dataclass
class StackedEnsemble:
    bases: dict[str, Any]  # name -> fitted ScoreModel; the order is the stacker's columns
    name: str = "ensemble"
    features: tuple[str, ...] = FEATURE_NAMES
    produces_probability: bool = True
    stacker: Pipeline | None = field(default=None, repr=False)

    def base_matrix(self, X: Array) -> NDArray[np.float64]:
        return np.column_stack(
            [transform_score(m.score(X), m.produces_probability) for m in self.bases.values()]
        )

    def fit(self, X: Array, y: Array, w: Array | None = None) -> StackedEnsemble:
        """Fit the stacker only; the base models must already be fitted."""
        return self.fit_matrix(self.base_matrix(X), y, w)

    def fit_matrix(self, Z: Array, y: Array, w: Array | None = None) -> StackedEnsemble:
        params = {} if w is None else {"lr__sample_weight": w}
        self.stacker = _make_stacker().fit(Z, np.asarray(y).astype(np.int8), **params)
        return self

    def score_matrix(self, Z: Array) -> NDArray[np.float64]:
        if self.stacker is None:
            raise RuntimeError("stacker is not fitted")
        p: NDArray[np.float64] = self.stacker.predict_proba(Z)[:, 1]
        return p

    def score(self, X: Array) -> NDArray[np.float64]:
        return self.score_matrix(self.base_matrix(X))

    def coefficients(self) -> dict[str, float]:
        """Log-odds weight per base, per standard deviation of its transformed score."""
        if self.stacker is None:
            raise RuntimeError("stacker is not fitted")
        lr = self.stacker.named_steps["lr"]
        out = {n: round(float(c), 4) for n, c in zip(self.bases, lr.coef_[0], strict=True)}
        out["intercept"] = round(float(lr.intercept_[0]), 4)
        return out


def crossfit_ensemble(Z: Array, y: Array, time_key: Array, method: Method) -> NDArray[np.float64]:
    """Out-of-fold calibrated ensemble scores on validation (stacker and calibrator both)."""
    yv = np.asarray(y).astype(np.int8)
    out = np.empty(len(yv), dtype=np.float64)
    a, b = temporal_halves(time_key)
    for fit_idx, pred_idx in ((a, b), (b, a)):
        stack = StackedEnsemble({}).fit_matrix(Z[fit_idx], yv[fit_idx])
        cal = Calibrator(method).fit(stack.score_matrix(Z[fit_idx]), yv[fit_idx])
        out[pred_idx] = cal.predict(stack.score_matrix(Z[pred_idx]))
    return out


def base_scores(models: Mapping[str, Any], X: Array) -> dict[str, NDArray[np.float64]]:
    return {n: np.asarray(m.score(X), dtype=np.float64) for n, m in models.items()}
