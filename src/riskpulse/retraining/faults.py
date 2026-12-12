"""Deliberately broken bundles for the guard's fault-injection tests (ADR-0026, ADR-0027).

Each wraps a working scorer and breaks one thing a real deployment can break. They are
picklable, so they go through the registry like any bundle, and they never come from
training: only tests and the drift experiment build them.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np
from numpy.typing import NDArray

from riskpulse.ml.scorer import Scorer


class PermutedModel:
    """A model fed its feature columns in the wrong order (a schema/serialisation bug)."""

    def __init__(self, base: Any, perm: NDArray[np.int64]) -> None:
        self.base, self.perm = base, perm
        self.name = f"{getattr(base, 'name', 'model')}_permuted"

    @property
    def features(self) -> tuple[str, ...]:
        f: tuple[str, ...] = self.base.features
        return f

    def score(self, X: NDArray[Any]) -> NDArray[np.float64]:
        s: NDArray[np.float64] = self.base.score(np.asarray(X)[:, self.perm])
        return s


def permuted(scorer: Scorer, seed: int = 0) -> Scorer:
    """``scorer`` with its feature columns shuffled before the model."""
    perm = np.random.default_rng(seed).permutation(len(scorer.features)).astype(np.int64)
    out = copy.deepcopy(scorer)
    out.model = PermutedModel(out.model, perm)
    return out


def scaled_thresholds(scorer: Scorer, factor: float) -> Scorer:
    """``scorer`` with review and decline thresholds multiplied by ``factor`` (a config bug)."""
    out = copy.deepcopy(scorer)
    out.thresholds = {k: v * factor for k, v in out.thresholds.items()}
    if out.policy is not None:
        out.policy = dataclasses.replace(
            out.policy,
            review_threshold=out.policy.review_threshold * factor,
            decline_threshold=out.policy.decline_threshold * factor,
        )
    return out
