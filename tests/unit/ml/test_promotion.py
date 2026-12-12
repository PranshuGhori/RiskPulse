"""ADR-0015 promotion policy: statistics, decisions and the evaluation ledger."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from riskpulse.features.spec import N_FEATURES
from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.decision import DecisionPolicy
from riskpulse.ml.metrics import ranking_metrics
from riskpulse.ml.promotion import (
    POLICY,
    POLICY_V2,
    POLICY_V3,
    POLICY_VERSION,
    PRIMARY,
    challenge,
    crossfit_calibrated,
    first_selection,
    paired_bootstrap,
    policy_version,
    record_evaluation,
    serving_check,
    single_row_check,
    stability_check,
)
from riskpulse.ml.scorer import Scorer


def _data(n: int = 40_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.01).astype(np.int8)
    cards = rng.integers(0, n // 4, n)
    signal = y * 2.5 + rng.normal(size=n)
    scores = {
        "logreg": signal + rng.normal(scale=0.6, size=n),  # weaker
        "hgb": signal + rng.normal(scale=0.2, size=n),  # stronger
        "random_forest": signal + rng.normal(scale=0.21, size=n),  # ~ hgb
    }
    return y, cards, scores


def test_policy_version_is_a_content_hash() -> None:
    # Pinned as recorded in ADR-0020: changing a pre-registered gate must be a visible edit.
    assert POLICY_VERSION == policy_version(POLICY_V3) == "3-3657b0aef2"
    # v2 keeps the version its Phase 4 records carry: the v3 fields are absent, not hashed.
    assert policy_version(POLICY_V2) == "2-c6f3f8672e"
    assert policy_version(dataclasses.replace(POLICY_V3, stability_fpr_ratio_max=1.5)) != (
        POLICY_VERSION
    )


def test_paired_bootstrap_points_match_metrics_and_are_deterministic() -> None:
    y, cards, scores = _data()
    a = paired_bootstrap(y, scores, cards, n_boot=50, seed=1)
    b = paired_bootstrap(y, scores, cards, n_boot=50, seed=1)
    for name, s in scores.items():
        assert a.point[name][PRIMARY] == pytest.approx(ranking_metrics(y, s)[PRIMARY])
        np.testing.assert_array_equal(a.reps[name][PRIMARY], b.reps[name][PRIMARY])
    d, lo, hi = a.delta("hgb", "logreg", PRIMARY)
    assert d > 0  # clearly better: whole interval above zero
    assert lo > 0
    assert hi >= lo


def test_first_selection_prefers_the_cheapest_statistically_tied_candidate() -> None:
    y, cards, scores = _data()
    boot = paired_bootstrap(y, scores, cards, n_boot=100)
    ok = {n: {"passed": True} for n in scores}
    dec = first_selection(boot, ok, POLICY.eligible)
    assert dec.details["leader"] in {"hgb", "random_forest"}
    assert dec.selected in {"hgb", "random_forest"}  # logreg is significantly worse
    assert not dec.details["candidates"]["logreg"]["not_significantly_worse"]
    # identical scores tie exactly: the cost order decides
    tied = {"logreg": scores["hgb"], "hgb": scores["hgb"]}
    dec2 = first_selection(paired_bootstrap(y, tied, cards, n_boot=50), ok, POLICY.eligible)
    assert dec2.selected == "logreg"


def test_serving_gate_applies_to_the_pick_in_cost_order() -> None:
    y, cards, scores = _data()
    tied = dict.fromkeys(POLICY.eligible, scores["hgb"])  # identical: all statistically tied
    boot = paired_bootstrap(y, tied, cards, n_boot=50)
    serving = {
        "logreg": {"passed": False},
        "hgb": {"passed": True},
        "random_forest": {"passed": True},
    }
    assert first_selection(boot, serving, POLICY.eligible).selected == "hgb"
    none = first_selection(boot, {"logreg": {"passed": False}}, POLICY.eligible)
    assert none.selected is None
    # Same shape as a selection: the report must still show why every candidate failed.
    assert none.details["candidates"]["logreg"]["serving"] == {"passed": False}
    assert set(none.details["candidates"]) == set(tied)


def test_challenge_requires_every_gate() -> None:
    y, cards, scores = _data()
    boot = paired_bootstrap(y, scores, cards, n_boot=100)
    ll = {"hgb": 0.05, "logreg": 0.06}
    win = challenge(boot, "hgb", "logreg", ll, {"passed": True})
    assert win.selected == "hgb", win.reason
    lose = challenge(boot, "logreg", "hgb", ll, {"passed": True})
    assert lose.selected == "hgb"
    assert "G1_improvement" in lose.reason
    bad_cal = challenge(boot, "hgb", "logreg", {"hgb": 0.1, "logreg": 0.06}, {"passed": True})
    assert bad_cal.selected == "logreg"
    assert "G4_calibration" in bad_cal.reason


def test_crossfit_calibration_is_out_of_fold() -> None:
    rng = np.random.default_rng(3)
    n = 4_000
    y = (rng.random(n) < 0.05).astype(np.int8)
    s = y + rng.normal(size=n)
    t = np.arange(n)
    oof = crossfit_calibrated(s, y, t, "platt")
    first_half_fit = Calibrator("platt").fit(s[: n // 2], y[: n // 2])
    np.testing.assert_allclose(oof[n // 2 :], first_half_fit.predict(s[n // 2 :]))


def test_ledger_marks_reopened_sets_as_burned(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    a = record_evaluation(ledger, dataset_fingerprint="abc", window="w", bundles={}, decision=None)
    b = record_evaluation(ledger, dataset_fingerprint="abc", window="w", bundles={}, decision=None)
    c = record_evaluation(ledger, dataset_fingerprint="abc", window="w2", bundles={}, decision=None)
    assert (a["already_burned"], b["already_burned"], c["already_burned"]) == (False, True, False)
    assert all(
        json.loads(x)["policy_version"] == POLICY_VERSION for x in ledger.read_text().splitlines()
    )


def test_serving_check_measures_a_single_thread_batch() -> None:
    class Fast:
        features = ("log_amount",)

        def score(self, X: np.ndarray) -> np.ndarray:
            return 1 / (1 + np.exp(-X[:, 0]))

    scorer = Scorer(Fast(), Calibrator("none"))
    out = serving_check(scorer, np.zeros((300, N_FEATURES), np.float32))
    assert out["batch_rows"] == 256
    assert out["passed"]
    assert out["spec_ok"]


class _Fast:
    name = "fast"
    features = ("log_amount",)
    produces_probability = True

    def score(self, X: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-X[:, 0].astype(np.float64)))


def _scorer(review: float = 0.9, decline: float = 0.99) -> Scorer:
    return Scorer(_Fast(), Calibrator("none"), policy=DecisionPolicy(decline, review))


def test_single_row_gate_times_the_serving_engine_and_applies_both_bounds() -> None:
    policy = dataclasses.replace(POLICY_V3, single_row_warmup=5, single_row_calls=200)
    X = np.zeros((300, N_FEATURES), np.float32)
    out = single_row_check(_scorer(), X, policy)
    # this toy model has no native implementation, so the gate times the Python path
    assert out["engine"] == "python"
    assert "no native implementation" in out["engine_reason"]
    assert out["calls"] == 200
    assert out["passed"] == (out["p50_ms"] <= 0.5 and out["p99_ms"] <= 2.0)
    strict = dataclasses.replace(policy, single_row_p50_ms=0.0, single_row_p99_ms=0.0)
    assert single_row_check(_scorer(), X, strict)["passed"] is False
    with pytest.raises(ValueError, match="no single-row gate"):
        single_row_check(_scorer(), X, POLICY_V2)


def _window(x: np.ndarray, y: np.ndarray) -> SimpleNamespace:
    X = np.zeros((len(x), N_FEATURES), np.float32)
    X[:, 0] = x
    return SimpleNamespace(X=X, y_asof=y, y_true=y)


def test_stability_gate_measures_realised_fpr_against_the_budget() -> None:
    rng = np.random.default_rng(0)
    n = 200_000
    y = np.zeros(n, np.int8)
    # thresholds on the logit scale: review at 1 % of legit rows, decline at 0.1 %
    z = rng.normal(size=n).astype(np.float32)
    review, decline = (1 / (1 + np.exp(-np.quantile(z, q))) for q in (0.99, 0.999))
    scorer = _scorer(float(review), float(decline))
    ok = stability_check(scorer, _window(z, y), POLICY_V3)
    assert ok["evaluable"]
    assert ok["passed"]
    assert abs(ok["review_fpr"] - 0.01) < 1e-3
    assert abs(ok["decline_fpr"] - 0.001) < 3e-4
    # the same thresholds a week later, on traffic that drifted upwards: about 1.5x budget
    drifted = stability_check(scorer, _window(z + 0.15, y), POLICY_V3)
    assert drifted["review_ratio"] > 1.25
    assert drifted["passed"] is False
    # too few legitimate rows: not evaluable, and the gate fails closed
    small = stability_check(scorer, _window(z[:1000], y[:1000]), POLICY_V3)
    assert small == {**small, "evaluable": False, "passed": False}
    assert stability_check(scorer, None, POLICY_V3)["passed"] is False


def test_challenge_fails_on_a_v3_gate_and_records_the_version() -> None:
    y, cards, scores = _data()
    boot = paired_bootstrap(y, scores, cards, n_boot=100)
    ll = {"hgb": 0.05, "logreg": 0.06}
    gates = {"G6_single_row": {"passed": True}, "G7_threshold_stability": {"passed": False}}
    dec = challenge(boot, "hgb", "logreg", ll, {"passed": True}, extra_gates=gates)
    assert dec.selected == "logreg"
    assert "G7_threshold_stability" in dec.reason
    assert dec.policy_version == POLICY_VERSION
    v2 = first_selection(boot, {"hgb": {"passed": True}}, POLICY.eligible, policy=POLICY_V2)
    assert v2.policy_version == policy_version(POLICY_V2)
