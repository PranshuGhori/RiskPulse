from __future__ import annotations

import numpy as np
import pytest

from riskpulse.ml.calibration import Calibrator, select_calibrator


def _data(n: int = 50_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_p = 1 / (1 + np.exp(-(rng.normal(size=n) * 1.5 - 5)))
    y = (rng.random(n) < true_p).astype(int)
    return true_p, y, np.arange(n)


def test_platt_fixes_overconfident_probabilities() -> None:
    p, y, t = _data()
    overconfident = np.clip(p * 8, 0, 1 - 1e-6)  # e.g. from downsampling without weights
    cal, losses = select_calibrator(overconfident, y, t)
    assert cal.method in {"platt", "isotonic"}
    assert losses[cal.method] < losses["none"]
    fixed = cal.predict(overconfident)
    assert fixed.sum() == pytest.approx(y.sum(), rel=0.1)


def test_well_calibrated_scores_are_left_close() -> None:
    p, y, t = _data(seed=2)
    cal, _ = select_calibrator(p, y, t)
    assert np.abs(cal.predict(p) - p).mean() < 0.002


def test_non_probability_scores_cannot_use_none() -> None:
    _, y, t = _data()
    scores = np.random.default_rng(0).normal(size=len(y)) * 10 + y * 5
    cal, losses = select_calibrator(scores, y, t)
    assert "none" not in losses
    out = cal.predict(scores)
    assert out.min() >= 0
    assert out.max() <= 1
    with pytest.raises(ValueError, match="not probabilities"):
        Calibrator("none").fit(scores, y).predict(scores)


def test_platt_is_strictly_monotone() -> None:
    p, y, _ = _data()
    cal = Calibrator("platt").fit(p, y)
    s = np.sort(p)
    assert np.all(np.diff(cal.predict(s)) >= 0)


def test_single_class_window_is_an_explicit_error() -> None:
    with pytest.raises(ValueError, match="single class"):
        select_calibrator(np.linspace(0, 1, 10), np.zeros(10), np.arange(10))
