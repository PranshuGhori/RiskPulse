"""The deployable scoring unit: model + calibrator + thresholds fixed on validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.ml.calibration import Calibrator


@dataclass
class Scorer:
    model: Any  # riskpulse.ml.models.ScoreModel
    calibrator: Calibrator
    thresholds: dict[str, float] = field(default_factory=dict)  # target FPR -> threshold

    @property
    def features(self) -> tuple[str, ...]:
        f: tuple[str, ...] = self.model.features
        return f

    def single_threaded(self) -> Scorer:
        """Pin estimator-level parallelism to one thread (the serving configuration).

        Per-row scoring is dominated by thread dispatch otherwise (docs/BENCHMARKS.md). OpenMP
        pools (HGB) are limited separately with ``threadpoolctl`` by the caller.
        """
        est = getattr(self.model, "estimator", None)
        if est is not None and hasattr(est, "get_params"):
            keys = [k for k in est.get_params(deep=True) if k == "n_jobs" or k.endswith("__n_jobs")]
            if keys:
                est.set_params(**dict.fromkeys(keys, 1))
        return self

    def predict_proba(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Calibrated fraud probability for rows of the full spec feature matrix."""
        return self.calibrator.predict(self.model.score(X))
