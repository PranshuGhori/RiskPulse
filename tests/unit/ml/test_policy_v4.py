"""ADR-0028 (proposed policy v4): G1 at either level, G2b, tie-robust thresholds, G8."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from riskpulse.features.spec import N_FEATURES
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.decision import DecisionPolicy, fit_policy
from riskpulse.ml.metrics import max_margin_threshold, threshold_for_fpr
from riskpulse.ml.promotion import (
    POLICIES,
    POLICY,
    POLICY_V2,
    POLICY_V3,
    POLICY_V4,
    PRIMARY,
    REVIEW,
    PairedBootstrap,
    challenge,
    policy_version,
    robustness_check,
)
from riskpulse.ml.scorer import Scorer


def test_v4_is_proposed_not_default_and_older_versions_are_unchanged() -> None:
    assert POLICY is POLICY_V3
    assert POLICIES[4] is POLICY_V4
    # the strings every earlier record carries (reports/phase4, the ledger, ADR-0027)
    assert policy_version(POLICY_V2) == "2-c6f3f8672e"
    assert policy_version(POLICY_V3) == "3-3657b0aef2"
    assert policy_version(POLICY_V4).startswith("4-")
    assert POLICY_V4.has_v4_gates
    assert not POLICY_V3.has_v4_gates
    # nothing v3 holds is relaxed
    for f in ("stability_fpr_ratio_max", "review_noninferiority", "pr_auc_noninferiority",
              "log_loss_ratio_max", "min_improvement", "primary_fpr", "review_fpr"):  # fmt: skip
        assert getattr(POLICY_V4, f) == getattr(POLICY_V3, f), f


def _boot(deltas: dict[str, tuple[float, float]], n: int = 2000) -> PairedBootstrap:
    """Challenger ``c`` vs incumbent ``i``: per metric, a normal Δ with (mean, sd)."""
    rng = np.random.default_rng(0)
    point: dict[str, dict[str, float]] = {"c": {}, "i": {}}
    reps: dict[str, dict[str, np.ndarray]] = {"c": {}, "i": {}}
    for metric in (PRIMARY, REVIEW, "pr_auc"):
        mean, sd = deltas.get(metric, (0.0, 0.001))
        point["i"][metric], point["c"][metric] = 0.8, 0.8 + mean
        reps["i"][metric] = np.full(n, 0.8)
        reps["c"][metric] = 0.8 + rng.normal(mean, sd, n)
    return PairedBootstrap(point, reps)


EXTRA = {
    "G6_single_row": {"passed": True},
    "G7_threshold_stability": {"passed": True},
    "G8_decision_robustness": {"passed": True},
}
LL = {"c": 0.05, "i": 0.05}


def _decide(boot: PairedBootstrap, policy):  # type: ignore[no-untyped-def]
    return challenge(boot, "c", "i", LL, {"passed": True}, policy=policy, extra_gates=EXTRA)


def test_a_significant_review_gain_promotes_under_v4_only() -> None:
    # ADR-0027 decision 154 in shape: +0.09 review, +0.007 [-0.014, +0.029] decline
    boot = _boot({REVIEW: (0.09, 0.014), PRIMARY: (0.007, 0.013)})
    assert _decide(boot, POLICY_V3).selected == "i"
    d4 = _decide(boot, POLICY_V4)
    assert d4.selected == "c"
    assert d4.details["G1_improvement"]["routes"] == ["review"]
    assert d4.details["G2b_decline_noninferiority"]["passed"] is True


def test_a_review_gain_cannot_buy_a_decline_loss() -> None:
    boot = _boot({REVIEW: (0.09, 0.014), PRIMARY: (-0.03, 0.01)})
    d4 = _decide(boot, POLICY_V4)
    assert d4.selected == "i"
    assert "G2b_decline_noninferiority" in d4.reason


def test_the_decline_route_is_stricter_under_v4_bonferroni() -> None:
    # lower 5th percentile above 0, 2.5th below: v3 promotes, v4 does not
    mean, sd = 0.02, 0.0105  # z(0.05)=1.645 -> +0.0027; z(0.025)=1.96 -> -0.0006
    boot = _boot({PRIMARY: (mean, sd), REVIEW: (0.0, 0.001)})
    assert _decide(boot, POLICY_V3).selected == "c"
    d4 = _decide(boot, POLICY_V4)
    assert d4.selected == "i"
    assert d4.details["G1_improvement"]["routes"] == []
    assert d4.details["G1_improvement"]["alpha_per_level"] == 0.025


def test_max_margin_threshold_moves_off_the_tie_without_changing_decisions() -> None:
    values = np.array([0.1, 0.2, 0.2, 0.2, 0.8])
    t = max_margin_threshold(0.2, values)
    assert 0.2 < t < 0.8
    assert t == pytest.approx(0.5)  # logit midpoint of 0.2 and 0.8 is logit 0
    assert np.array_equal(values > 0.2, values > t)
    assert max_margin_threshold(0.8, values) == 0.8  # nothing above: unchanged
    assert max_margin_threshold(float("inf"), values) == float("inf")


def test_fit_policy_max_margin_keeps_validation_decisions_and_reports_both() -> None:
    rng = np.random.default_rng(1)
    n = 50_000
    y = (rng.random(n) < 0.01).astype(np.int8)
    # a step-shaped calibrated score: 21 % of rows on one value, as the isotonic plateau
    p = np.where(rng.random(n) < 0.21, 0.000374, rng.choice([0.0001, 0.00133, 0.0085, 0.2], n))
    p = np.where(y == 1, rng.choice([0.0085, 0.2, 0.6], n), p)
    X = np.zeros((n, N_FEATURES), np.float32)
    v3, _ = fit_policy(y, p, X, ())
    v4, report = fit_policy(y, p, X, (), placement="max_margin")
    assert np.array_equal(v3.decide(p, X), v4.decide(p, X))
    assert v3.review_threshold in set(p)  # v3 sits on a calibrated value ...
    assert v4.review_threshold not in set(p)  # ... v4 does not
    assert report["placement"]["review"] == [v3.review_threshold, v4.review_threshold]
    with pytest.raises(ValueError, match="unknown threshold placement"):
        fit_policy(y, p, X, (), placement="nearest")


class _Id:
    features = ("amount_log",)
    name = "id"

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X[:, 0], np.float64)


def test_g8_fails_a_threshold_on_a_plateau_and_passes_it_off() -> None:
    p = np.r_[np.full(2100, 0.000374), np.linspace(0.001, 0.9, 7900)]
    X = np.zeros((len(p), N_FEATURES), np.float32)
    X[:, 0] = p
    va = SimpleNamespace(X=X)
    on = Scorer(_Id(), Calibrator("none"), policy=DecisionPolicy(0.5, 0.000374))
    off_t = max_margin_threshold(0.000374, p.astype(np.float32).astype(np.float64))
    off = Scorer(_Id(), Calibrator("none"), policy=DecisionPolicy(0.5, off_t))
    g_on, g_off = robustness_check(on, va, POLICY_V4), robustness_check(off, va, POLICY_V4)
    assert g_on["review"]["share"] == pytest.approx(0.21, abs=1e-3)
    assert g_on["passed"] is False
    assert g_off["passed"] is True
    with pytest.raises(ValueError, match="no robustness gate"):
        robustness_check(on, va, POLICY_V3)


def test_threshold_for_fpr_returns_a_tied_value_the_problem_v4_fixes() -> None:
    y = np.zeros(1000, np.int8)
    p = np.r_[np.full(900, 0.1), np.full(100, 0.5)]
    t = threshold_for_fpr(y, p, 0.05)
    assert t == 0.5  # on the 100 tied rows; none flagged: realised FPR 0 under a 5 % budget
    assert float((p > t).mean()) == 0.0
