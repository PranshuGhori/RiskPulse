"""ADR-0015 promotion policy: statistics, decisions and the evaluation ledger."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from riskpulse.ml.calibration import Calibrator
from riskpulse.ml.metrics import ranking_metrics
from riskpulse.ml.promotion import (
    POLICY,
    POLICY_VERSION,
    PRIMARY,
    challenge,
    crossfit_calibrated,
    first_selection,
    paired_bootstrap,
    record_evaluation,
    serving_check,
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
    assert POLICY_VERSION.startswith("1-")
    assert len(POLICY_VERSION) == 12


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
    assert first_selection(boot, {}, POLICY.eligible).selected is None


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
    out = serving_check(scorer, np.zeros((300, 34), np.float32))
    assert out["batch_rows"] == 256
    assert out["passed"]
    assert out["spec_ok"]
