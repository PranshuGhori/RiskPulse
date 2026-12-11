"""Our metrics must agree with scikit-learn where both exist, and behave at the edges."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import average_precision_score, roc_auc_score

from riskpulse.ml import metrics as m


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    n=st.integers(20, 400),
    ties=st.booleans(),
    weighted=st.booleans(),
)
def test_ap_and_auc_match_sklearn(seed: int, n: int, ties: bool, weighted: bool) -> None:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    y[0], y[1] = 1, 0
    s = rng.normal(size=n) + y
    if ties:
        s = np.round(s, 1)  # many tied scores
    w = rng.uniform(0.1, 3.0, n) if weighted else None
    assert m.average_precision(y, s, w) == pytest.approx(
        average_precision_score(y, s, sample_weight=w), abs=1e-12
    )
    assert m.roc_auc(y, s, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)
    r = m.ranking_metrics(y, s, w)
    assert r["pr_auc"] == pytest.approx(m.average_precision(y, s, w))
    for t in m.FPR_TARGETS:
        assert r[f"recall_at_fpr_{t:g}"] == pytest.approx(m.recall_at_fpr(y, s, t, w))


def test_ties_cannot_inflate_ap() -> None:
    # All scores tied: any order is arbitrary, so AP must equal prevalence.
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    assert m.average_precision(y, np.zeros(10)) == pytest.approx(0.2)


def test_recall_at_fpr_and_threshold() -> None:
    y = np.array([0] * 1000 + [1] * 10)
    s = np.r_[np.linspace(0, 1, 1000), np.full(10, 0.995)]
    # 5 negatives score above 0.995 -> FPR 0.5% when positives are caught
    assert m.recall_at_fpr(y, s, 0.01) == 1.0
    assert m.recall_at_fpr(y, s, 0.001) == 0.0
    thr = m.threshold_for_fpr(y, s, 0.01)
    assert np.mean(s[y == 0] > thr) <= 0.01


def test_operating_point_realised_rates() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1])
    op = m.operating_point(
        y, p, threshold=0.5, target_fpr=0.25, amount=np.array([100, 1, 5, 5, 5, 5])
    )
    assert op.recall == 0.5
    assert op.fpr == 0.25
    assert op.precision == 0.5
    assert op.amount_recall == pytest.approx(100 / 101)


def test_calibration_of_perfectly_calibrated_scores() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.2, 200_000)
    y = (rng.random(len(p)) < p).astype(int)
    c = m.calibration(y, p)
    assert c["ece_adaptive"] < 0.005
    assert c["expected_positives"] == pytest.approx(c["observed_positives"], rel=0.02)


def test_cluster_bootstrap_ci_contains_point_and_widens_with_clustering() -> None:
    rng = np.random.default_rng(1)
    n = 20_000
    y = (rng.random(n) < 0.01).astype(int)
    s = rng.normal(size=n) + 2 * y
    indep = m.cluster_bootstrap(y, s, np.arange(n), n_boot=100)
    # Same data with each positive duplicated into a 5-row cluster of identical rows
    yc, sc = np.repeat(y, 5), np.repeat(s, 5)
    clustered = m.cluster_bootstrap(yc, sc, np.repeat(np.arange(n), 5), n_boot=100)
    rowwise = m.cluster_bootstrap(yc, sc, np.arange(5 * n), n_boot=100)
    for d in (indep, clustered):
        assert d["pr_auc"]["ci_low"] <= d["pr_auc"]["value"] <= d["pr_auc"]["ci_high"]
    width = lambda d: d["pr_auc"]["ci_high"] - d["pr_auc"]["ci_low"]  # noqa: E731
    assert width(clustered) > 1.5 * width(rowwise)  # row resampling would understate
