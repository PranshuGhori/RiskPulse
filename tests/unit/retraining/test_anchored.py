"""Guard v2 (ADR-0028 V4-5, proposed): the card-anchored ratio alongside the paired band."""

from __future__ import annotations

import math

import numpy as np
import pytest

from riskpulse.ml.decision import APPROVE, DECLINE, REVIEW
from riskpulse.retraining.anchored import (
    AnchoredCanary,
    AnchoredConfig,
    anchored_interval,
    card_flag_rates,
)
from riskpulse.retraining.canary import GuardrailConfig

RATES = {"review": 0.01, "decline": 0.002}
CFG = GuardrailConfig(min_rows=50_000, check_every=10_000, bake_rows=200_000)


def _codes(n: int, review: float, decline: float, seed: int) -> np.ndarray:
    u = np.random.default_rng(seed).random(n)
    return np.where(u < decline, DECLINE, np.where(u < review, REVIEW, APPROVE)).astype(np.int8)


def _bake(new_review: float, anchors: dict[str, dict[str, float]]) -> AnchoredCanary:
    c = AnchoredCanary(anchors, CFG)
    for i in range(20):
        new = _codes(10_000, new_review, 0.002, seed=i)
        ref = _codes(10_000, 0.01, 0.002, seed=1000 + i)
        v = c.add(new, ref, np.zeros(10_000))
        if v.status in ("breach", "passed"):
            break
    return c


def test_interval_matches_the_formula() -> None:
    a, lo, hi = anchored_interval(300, 400, 0.01, 0.012, 2.5758)
    expect = (300.5 / 400.5) * (0.012 / 0.01)
    half = 2.5758 * math.sqrt(1 / 300.5 + 1 / 400.5)
    assert a == pytest.approx(expect)
    assert (lo, hi) == pytest.approx((expect * math.exp(-half), expect * math.exp(half)))


def test_a_30_percent_review_drop_breaches_the_anchored_ratio_only() -> None:
    c = _bake(0.007, {"new": RATES, "ref": RATES})
    v = c.verdict
    assert v.status == "breach"
    assert "review anchored ratio" in v.reason
    assert 0.5 < v.ratios["review"] < 2.0  # the paired band alone would have passed it
    assert v.ratios["review_anchored_hi"] < AnchoredConfig().low


def test_a_different_validation_operating_point_is_not_a_fault() -> None:
    # The new model flags 30 % less live, and also flagged 30 % less on its own validation:
    # it behaves as judged, so anchoring cancels the difference.
    c = _bake(0.007, {"new": {"review": 0.007, "decline": 0.002}, "ref": RATES})
    assert c.verdict.status == "passed"
    assert c.verdict.ratios["review_anchored"] == pytest.approx(1.0, abs=0.06)


def test_card_rates_are_required_for_anchoring() -> None:
    assert card_flag_rates({"reference_profile": {"flag_rates": RATES}}) == RATES
    assert card_flag_rates({"model": "base"}) is None
    assert card_flag_rates({"reference_profile": {"flag_rates": {"review": 0.01}}}) is None
    assert card_flag_rates({"reference_profile": {"flag_rates": {**RATES, "decline": 0}}}) is None
