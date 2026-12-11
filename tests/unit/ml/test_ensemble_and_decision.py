"""Stacked ensemble (out-of-fold evaluation) and the decision policy with escalation rules."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pytest

from riskpulse.features.spec import FEATURE_INDEX, FEATURE_NAMES
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.decision import (
    APPROVE,
    DECLINE,
    IMPOSSIBLE_TRAVEL,
    REVIEW,
    DecisionPolicy,
    EscalationRule,
    fit_policy,
)
from riskpulse.ml.ensemble import StackedEnsemble, crossfit_ensemble, transform_score
from riskpulse.ml.promotion import POLICY, temporal_halves
from riskpulse.ml.scorer import Scorer

SPEED = FEATURE_INDEX["log_speed_kmh"]


@dataclass
class _Col:
    """A stand-in base model that scores one feature column."""

    col: int
    produces_probability: bool

    def score(self, X: np.ndarray) -> np.ndarray:
        v = X[:, self.col].astype(np.float64)
        return 1.0 / (1.0 + np.exp(-v)) if self.produces_probability else np.exp(v)


def _xy(n: int = 6000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    logit = -5 + 1.5 * X[:, 0] + 1.0 * X[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int8)
    return X, y


# --------------------------------------------------------------------------- ensemble
def test_transform_score() -> None:
    assert transform_score(np.array([0.5]), True)[0] == pytest.approx(0.0)
    assert np.isfinite(transform_score(np.array([0.0, 1.0]), True)).all()
    assert transform_score(np.array([np.e - 1e-6]), False)[0] == pytest.approx(1.0)
    assert np.isfinite(transform_score(np.array([0.0]), False)).all()


def test_stacker_combines_bases_and_reports_coefficients() -> None:
    X, y = _xy()
    ens = StackedEnsemble({"a": _Col(0, True), "b": _Col(1, False), "noise": _Col(5, True)})
    with pytest.raises(RuntimeError, match="not fitted"):
        ens.score(X)
    ens.fit(X, y)
    p = ens.score(X)
    assert np.all((p > 0) & (p < 1))
    c = ens.coefficients()
    assert set(c) == {"a", "b", "noise", "intercept"}
    assert c["a"] > c["b"] > abs(c["noise"])


def test_crossfit_ensemble_is_out_of_fold() -> None:
    """Scores for one half depend only on the other half's labels."""
    X, y = _xy()
    ts = np.arange(len(y))
    Z = StackedEnsemble({"a": _Col(0, True), "b": _Col(1, True)}).base_matrix(X)
    oof = crossfit_ensemble(Z, y, ts, "platt")
    a, b = temporal_halves(ts)
    y2 = y.copy()
    y2[b] = 1 - y2[b]  # scramble the second half's labels
    oof2 = crossfit_ensemble(Z, y2, ts, "platt")
    np.testing.assert_array_equal(oof[b], oof2[b])  # predicted from half A only
    assert not np.array_equal(oof[a], oof2[a])  # half A's scores come from half B's fit


def test_phase4_families_are_appended_to_the_cost_order() -> None:
    assert POLICY.eligible == ("logreg", "hgb", "random_forest", "mlp", "ensemble")


# --------------------------------------------------------------------------- decisions
def test_rule_and_policy_decisions() -> None:
    X = np.zeros((4, len(FEATURE_NAMES)))
    X[1, SPEED] = np.log1p(5000.0)
    assert IMPOSSIBLE_TRAVEL.hits(X).tolist() == [False, True, False, False]
    pol = DecisionPolicy(0.9, 0.5, (IMPOSSIBLE_TRAVEL,))
    p = np.array([0.1, 0.1, 0.95, 0.6])
    assert pol.decide(p, X).tolist() == [APPROVE, REVIEW, DECLINE, REVIEW]
    assert pol.decide(p).tolist() == [APPROVE, APPROVE, DECLINE, REVIEW]  # no X: no rules
    assert pol.to_dict()["rules"][0]["name"] == "impossible_travel"


def _policy_data(rule_on_positives: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    n = 20_000
    y = (rng.random(n) < 0.02).astype(np.int8)
    z = rng.normal(size=n) + 2.5 * y  # overlapping classes: thresholds trade recall
    p = 1.0 / (1.0 + np.exp(-(z - 4.0)))
    X = np.zeros((n, len(FEATURE_NAMES)))
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if rule_on_positives:
        # the rule catches low-scoring positives the model misses, at a tiny FPR cost
        missed = pos[np.argsort(p[pos])[:40]]
        X[missed, SPEED] = 10.0
        X[neg[:20], SPEED] = 10.0
    else:
        X[neg[:150], SPEED] = 10.0  # fires on legitimate traffic only
    return y, p, X


def test_fit_policy_ships_a_useful_rule_within_the_budget() -> None:
    y, p, X = _policy_data(rule_on_positives=True)
    pol, rep = fit_policy(y, p, X)
    assert rep["enabled"] is True
    assert pol.rules == (IMPOSSIBLE_TRAVEL,)
    flagged = pol.decide(p, X) >= REVIEW
    assert flagged[y == 0].mean() <= 0.01  # rules spend the budget, never add to it
    assert rep["joint"]["review_recall"] >= rep["model_only"]["review_recall"]
    assert pol.review_threshold >= rep["model_only"]["review_threshold"]


def test_fit_policy_drops_a_rule_that_costs_recall() -> None:
    y, p, X = _policy_data(rule_on_positives=False)
    pol, rep = fit_policy(y, p, X)
    assert rep["enabled"] is False
    assert pol.rules == ()
    assert "lower recall" in rep["reason"]


def test_fit_policy_rejects_rules_over_budget_and_handles_no_rules() -> None:
    y, p, X = _policy_data(rule_on_positives=False)
    X[:, SPEED] = 10.0  # fires everywhere
    pol, rep = fit_policy(y, p, X)
    assert rep["enabled"] is False
    assert "exceed" in rep["reason"]
    pol2, rep2 = fit_policy(y, p, X, ())
    assert pol2.rules == ()
    assert rep2["reason"] == "no rules configured"
    assert pol.review_threshold == pol2.review_threshold


def test_scorer_decides_with_or_without_a_policy() -> None:
    X = np.zeros((2, len(FEATURE_NAMES)))
    X[0, SPEED] = 10.0
    thr = {"0.001": 0.9, "0.01": 0.5}
    plain = Scorer(model=None, calibrator=Calibrator("none"), thresholds=thr)
    assert plain.decide(np.array([0.1, 0.95]), X).tolist() == [APPROVE, DECLINE]
    ruled = Scorer(None, Calibrator("none"), thr, DecisionPolicy(0.9, 0.5, (IMPOSSIBLE_TRAVEL,)))
    assert ruled.decide(np.array([0.1, 0.95]), X).tolist() == [REVIEW, DECLINE]
    assert ruled.decide(np.array([0.1, 0.95])).tolist() == [APPROVE, DECLINE]  # degraded


def test_scorers_pickled_before_phase4_load_without_a_policy() -> None:
    sc = Scorer(model=None, calibrator=Calibrator("none"), thresholds={"0.001": 0.9, "0.01": 0.5})
    del sc.__dict__["policy"]  # what a Phase 3 pickle holds
    restored = pickle.loads(pickle.dumps(sc))  # noqa: S301 -- our own object
    assert restored.policy is None
    assert restored.decide(np.array([0.6])).tolist() == [REVIEW]


def test_custom_rule_threshold_units() -> None:
    r = EscalationRule("x", "log_amount", 2.0)
    X = np.zeros((2, len(FEATURE_NAMES)))
    X[0, FEATURE_INDEX["log_amount"]] = 2.5
    assert r.hits(X).tolist() == [True, False]
