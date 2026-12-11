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

    def predict_proba(self, X: NDArray[Any]) -> NDArray[np.float64]:
        """Calibrated fraud probability for rows of the full spec feature matrix."""
        return self.calibrator.predict(self.model.score(X))
