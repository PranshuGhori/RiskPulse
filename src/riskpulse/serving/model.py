"""Load the served bundle from a model directory (ADR-0029).

A SageMaker model artifact (``model.tar.gz``, extracted to ``/opt/ml/model``) is a
registry directory as :class:`~riskpulse.ml.registry.Registry` writes it. Loading goes
through the registry, so the same checks guard the container as the streaming scorer:
the file's SHA-256 must match its card before anything is unpickled, and the bundle's
feature spec must be the code's. The champion is served, on the engine ADR-0019 selects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.ml.native import EngineMode, select_engine
from riskpulse.ml.registry import Registry


@dataclass
class ServedModel:
    scorer: Any
    bundle_id: str
    engine: str
    engine_report: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dir(cls, model_dir: Path, engine: EngineMode = "auto") -> ServedModel:
        reg = Registry(model_dir)
        bid = reg.champion()
        if bid is None:
            raise RuntimeError(f"{model_dir} has no champion to serve")
        scorer, report = select_engine(reg.load(bid).single_threaded(), engine)
        return cls(scorer, bid, str(report["engine"]), report)

    def score(self, X: NDArray[np.float32]) -> tuple[NDArray[np.float64], NDArray[np.int8]]:
        p = np.asarray(self.scorer.predict_proba(X), dtype=np.float64)
        return p, np.asarray(self.scorer.decide(p, X), dtype=np.int8)
