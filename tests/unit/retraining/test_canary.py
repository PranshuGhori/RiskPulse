from __future__ import annotations

import numpy as np
import pytest

from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.decision import DecisionPolicy
from riskpulse.ml.scorer import Scorer
from riskpulse.retraining.canary import GuardrailConfig, PairedCanary, paired_check
from riskpulse.retraining.faults import permuted, scaled_thresholds

CFG = GuardrailConfig(min_rows=2_000, check_every=500, bake_rows=8_000)


class FirstColumn:
    name = "first_column"
    features: tuple[str, ...] = ("a", "b", "c")

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X[:, 0], dtype=np.float64)


def _scorer() -> Scorer:
    # review above 0.9 (10 % of uniform rows), decline above 0.99 (1 %)
    return Scorer(FirstColumn(), Calibrator("none"), {}, DecisionPolicy(0.99, 0.9))


def _rows(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((n, 3)).astype(np.float32)


def test_same_model_passes_the_bake() -> None:
    v = paired_check(_scorer(), _scorer(), _rows(10_000), CFG)
    assert v.status == "passed"
    assert v.ratios == {"review": 1.0, "decline": 1.0}
    assert v.rows >= CFG.bake_rows


def test_no_verdict_before_min_rows() -> None:
    v = paired_check(scaled_thresholds(_scorer(), 0.5), _scorer(), _rows(1_000), CFG)
    assert v.status == "insufficient"  # an obvious fault, but too few rows to judge


@pytest.mark.parametrize(
    ("factor", "breach"),
    [
        (0.5, True),  # review flags 55 % of rows instead of 10 %
        (0.995, False),  # review 10.4 %, decline 1.5 %: inside the band
        (1.02, True),  # decline threshold above 1: nothing is ever declined
    ],
)
def test_threshold_faults(factor: float, breach: bool) -> None:
    bad = scaled_thresholds(_scorer(), factor)
    v = paired_check(bad, _scorer(), _rows(10_000), CFG, chunk=500)
    assert (v.status == "breach") is breach, v
    if breach:
        assert v.rows < 10_000  # stopped at the first failing check point


def test_permuted_features_breach() -> None:
    class Mixed(FirstColumn):
        def score(self, X: np.ndarray) -> np.ndarray:
            return np.asarray(X[:, 0] ** 4, dtype=np.float64)  # column 0 dominates

    base = Scorer(Mixed(), Calibrator("none"), {}, DecisionPolicy(0.95, 0.6))
    X = _rows(10_000)
    X[:, 1] = 0.0  # a column that is never large: scoring it flags nothing
    bad = permuted(base, seed=3)
    assert sorted(bad.model.perm.tolist()) == [0, 1, 2]
    bad.model.perm = np.array([1, 0, 2])  # column 1 where column 0 belongs
    assert paired_check(bad, base, X, CFG, chunk=500).status == "breach"
    assert np.array_equal(base.predict_proba(X), _scorer_like(base).predict_proba(X))


def _scorer_like(s: Scorer) -> Scorer:
    return Scorer(s.model, s.calibrator, s.thresholds, s.policy)


def test_non_finite_scores_breach_at_once() -> None:
    c = PairedCanary(CFG)
    codes = np.zeros(10, dtype=np.int8)
    v = c.add(codes, codes, np.array([0.1] * 9 + [np.nan]))
    assert v.status == "breach"
    assert "non-finite" in v.reason
    assert c.add(codes, codes, np.zeros(10)).status == "breach"  # final


def test_length_mismatch_is_an_error() -> None:
    with pytest.raises(ValueError, match="length"):
        PairedCanary(CFG).add(np.zeros(3), np.zeros(2), np.zeros(3))
