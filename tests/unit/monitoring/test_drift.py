"""Drift statistics, reference profiles and the sliding window (ADR-0021)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from riskpulse.cli import app
from riskpulse.features.backfill import MANIFEST_FILE
from riskpulse.features.spec import FEATURE_INDEX, FEATURE_SPEC_VERSION, FEATURES, N_FEATURES
from riskpulse.monitoring.drift import (
    CALENDAR_FEATURES,
    EPS,
    DriftWindow,
    ReferenceProfile,
    build_profile,
    drift_rows,
    fit_binning,
    ks_statistic,
    offline_report,
    psi,
    severity,
)
from riskpulse.online import metrics as om
from riskpulse.online.scoring import DriftMonitor, _profile


def _matrix(n: int, seed: int = 0, shift: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = np.zeros((n, N_FEATURES), np.float32)
    for j, f in enumerate(FEATURES):
        if f.kind == "binary":
            X[:, j] = rng.random(n) < 0.2 + shift / 10
        elif f.kind == "categorical":
            X[:, j] = rng.choice([5411, 5812, 5999, 4829], size=n)
        else:
            X[:, j] = rng.normal(shift, 1.0, size=n)
    return X


def test_psi_is_zero_on_identical_shares_and_finite_on_empty_bins() -> None:
    r = np.array([0.5, 0.5, 0.0])
    assert psi(r, r) == 0.0
    v = psi(r, np.array([0.0, 0.5, 0.5]))
    assert np.isfinite(v)
    assert v > 0.25
    # The floor bounds an empty bin's contribution.
    assert v == pytest.approx(2 * (0.5 - EPS) * np.log(0.5 / EPS))


def test_severity_bands() -> None:
    assert severity(0.05) == "stable"
    assert severity(0.2) == "moderate"
    assert severity(0.3) == "significant"


def test_numeric_bins_keep_point_masses_together_and_nan_apart() -> None:
    x = np.concatenate([np.zeros(700), np.linspace(1, 10, 300), [np.nan] * 10])
    b = fit_binning("x", "numeric", x)
    assert 0.0 in b.edges  # the 70% point mass collapses decile edges into one bin
    assert len(set(b.edges)) == len(b.edges)
    idx = b.assign(x)
    assert len(set(idx[:700])) == 1
    assert set(idx[-10:]) == {b.n_bins - 1}
    assert sum(b.ref) == pytest.approx(1.0)
    assert b.psi(b.shares(x)) == pytest.approx(0.0)
    assert b.psi(b.shares(np.full(100, -1.0))) > 0.25  # below the reference minimum


def test_a_point_mass_at_the_top_does_not_hide_shifts_below_it() -> None:
    capped = np.minimum(np.random.default_rng(0).poisson(50, 10_000), 10).astype(float)
    assert np.mean(capped == 10) > 0.99
    b = fit_binning("n", "numeric", capped)
    moved = np.concatenate([np.full(7_000, 10.0), np.full(3_000, 2.0)])
    assert b.psi(b.shares(moved)) > 0.25  # 30% now below the cap


def test_categorical_bins_send_unseen_values_to_other() -> None:
    b = fit_binning("mcc", "categorical", np.array([1.0, 1.0, 2.0, 3.0]))
    assert b.categories[0] == 1.0
    assert list(b.assign(np.array([1.0, 2.0, 3.0, 99.0]))) == [0, 1, 2, 3]
    assert b.psi(b.shares(np.array([99.0] * 10))) > 0.25  # all-new categories is drift


def test_ks_statistic() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=5_000)
    assert ks_statistic(a, a) == 0.0
    assert ks_statistic(a, a + 1.0) > 0.3
    assert np.isnan(ks_statistic(a, np.array([np.nan])))


def test_profile_round_trips_through_json_and_detects_a_shift() -> None:
    ref = _matrix(20_000)
    scores = np.random.default_rng(2).random(len(ref))
    codes = (scores > 0.99).astype(np.int8) + (scores > 0.999)
    prof = build_profile(
        ref, window="valid", feature_spec_version=FEATURE_SPEC_VERSION, scores=scores,
        decisions=codes, review_code=1, decline_code=2,
    )  # fmt: skip
    assert prof.flag_rates["review"] == pytest.approx(0.01, abs=0.003)
    again = ReferenceProfile.from_dict(json.loads(json.dumps(prof.to_dict())))
    assert again == prof
    rows = drift_rows(
        prof, ref, [("same", _matrix(20_000, seed=3)), ("moved", _matrix(20_000, 4, 1.0))]
    )
    j = "log_amount"
    same = next(r for r in rows if r["window"] == "same" and r["feature"] == j)
    moved = next(r for r in rows if r["window"] == "moved" and r["feature"] == j)
    assert same["severity"] == "stable"
    assert moved["severity"] == "significant"
    assert moved["ks"] > same["ks"]
    with pytest.raises(ValueError, match="feature columns"):
        build_profile(ref[:, :3], window="w", feature_spec_version="x")
    with pytest.raises(ValueError, match="unsupported"):
        ReferenceProfile.from_dict({**prof.to_dict(), "version": 99})


def test_window_matches_a_batch_recomputation_after_wrapping() -> None:
    ref = _matrix(10_000)
    scores = np.random.default_rng(5).random(len(ref))
    prof = build_profile(ref, window="v", feature_spec_version="x", scores=scores)
    w = DriftWindow(prof, size=1_000)
    stream = _matrix(3_500, seed=6, shift=0.5)
    s = np.random.default_rng(7).random(len(stream))
    flags = s > 0.9
    for lo in range(0, len(stream), 300):  # uneven batches wrap the ring several times
        hi = lo + 300
        w.add(stream[lo:hi], s[lo:hi], flags[lo:hi], flags[lo:hi] & (s[lo:hi] > 0.99))
    assert w.filled == 1_000
    tail = stream[-1_000:]
    expect = {b.name: b.psi(b.shares(tail[:, FEATURE_INDEX[b.name]])) for b in prof.features
              if b.name not in CALENDAR_FEATURES}  # fmt: skip
    got = w.psi()
    for name, v in expect.items():
        assert got[name] == pytest.approx(v, abs=1e-12)
    assert got["score"] == pytest.approx(prof.score.psi(prof.score.shares(s[-1_000:])), abs=1e-12)  # type: ignore[union-attr]
    assert w.flag_rates()["review"] == pytest.approx(flags[-1_000:].mean())
    assert not CALENDAR_FEATURES & set(got)
    # A batch larger than the window keeps only its newest rows.
    w.add(stream, s, flags, flags)
    assert w.filled == 1_000
    assert w.psi()["log_amount"] == pytest.approx(expect["log_amount"], abs=1e-12)
    with pytest.raises(ValueError, match="positive"):
        DriftWindow(prof, size=0)


def test_monitor_exports_gauges_on_a_schedule() -> None:
    prof = build_profile(_matrix(5_000), window="v", feature_spec_version="x",
                         scores=np.linspace(0, 1, 5_000), decisions=np.zeros(5_000),
                         review_code=1, decline_code=2)  # fmt: skip
    now = [0.0]
    mon = DriftMonitor(prof, window=500, export_every_s=5.0, clock=lambda: now[0], flush_rows=1)
    assert om.DRIFT_FLAG_RATE_REFERENCE.labels("review")._value.get() == 0.0
    X = _matrix(200, seed=9, shift=2.0)
    mon.observe(X, np.full(200, 0.5), np.full(200, 1, np.int8))
    assert mon.window.filled == 0  # observe only buffers
    assert mon.flush()
    assert om.DRIFT_WINDOW_ROWS._value.get() == 200
    assert om.DRIFT_PSI.labels("log_amount")._value.get() > 0.25
    assert om.DRIFT_FLAG_RATE.labels("review")._value.get() == 1.0
    mon.observe(X, np.full(200, 0.5), np.zeros(200, np.int8))
    assert mon.flush()
    assert om.DRIFT_WINDOW_ROWS._value.get() == 200  # not exported again within 5 s
    now[0] = 6.0
    mon.observe(X, np.full(200, 0.5), np.zeros(200, np.int8))
    assert mon.flush()
    assert om.DRIFT_WINDOW_ROWS._value.get() == 500  # 600 seen, window holds 500
    assert om.DRIFT_FLAG_RATE.labels("review")._value.get() == pytest.approx(100 / 500)


def test_monitor_amortises_small_batches() -> None:
    prof = build_profile(_matrix(2_000), window="v", feature_spec_version="x")
    now = [0.0]
    mon = DriftMonitor(prof, window=1_000, clock=lambda: now[0], flush_rows=256, flush_every_s=1.0)
    assert mon.flush() is False  # nothing pending
    X = _matrix(300, seed=3)
    for i in range(100):  # one-row batches, as the scorer often sees
        mon.observe(X[i : i + 1], np.zeros(1), np.zeros(1, np.int8))
    now[0] = 0.0
    mon._last_flush = 0.0  # a flush just happened
    assert mon.flush() is False  # 100 rows, under 1 s: wait
    now[0] = 1.5
    assert mon.flush() is True  # the time bound applies
    assert mon.window.filled == 100
    for i in range(256):
        mon.observe(X[i : i + 1], np.zeros(1), np.zeros(1, np.int8))
    assert mon.flush() is True  # the row bound applies
    assert mon.window.filled == 356
    mon.observe(X[:1], np.zeros(1), np.zeros(1, np.int8))
    assert mon.flush(force=True) is True


def test_card_profile_loading_tolerates_old_bundles_and_rejects_other_specs() -> None:
    assert _profile({}) is None
    prof = build_profile(_matrix(1_000), window="v", feature_spec_version="2-old")
    assert _profile({"reference_profile": prof.to_dict()}) is None
    ok = build_profile(_matrix(1_000), window="v", feature_spec_version=FEATURE_SPEC_VERSION)
    assert _profile({"reference_profile": ok.to_dict()}) == ok


def test_offline_report_over_a_backfill(features_dir: Path) -> None:
    rep = offline_report(features_dir, [(5, 7), (7, 10)], reference_days=(2, 5))
    assert rep["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert rep["windows_read"] == [[5, 7], [7, 10]]
    assert len(rep["rows"]) == 2 * N_FEATURES
    # Sub-week windows: calendar features are never flagged.
    assert not {r["feature"] for r in rep["flagged"]} & CALENDAR_FEATURES
    with pytest.raises(ValueError, match="exactly one"):
        offline_report(features_dir, [(5, 7)])


def test_reading_a_backfill_from_another_spec_is_refused(
    features_dir: Path, tmp_path: Path
) -> None:
    other = tmp_path / "old"
    shutil.copytree(features_dir, other)
    man = json.loads((other / MANIFEST_FILE).read_text())
    man["feature_spec_version"] = "2-35179eb398"
    (other / MANIFEST_FILE).write_text(json.dumps(man))
    with pytest.raises(ValueError, match="re-run the backfill"):
        offline_report(other, [(5, 7)], reference_days=(2, 5))


def test_cli_drift_report(features_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "drift.json"
    args = ["monitor", "drift", str(features_dir), "--days", "5:10", "--reference", "2:5"]
    res = CliRunner().invoke(app, [*args, "--by", "2", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["windows_read"] == [[5, 7], [7, 9], [9, 10]]
    assert len(json.loads(out.read_text())["rows"]) == 3 * N_FEATURES
    bad = CliRunner().invoke(app, ["monitor", "drift", str(features_dir), "--days", "5:10"])
    assert bad.exit_code != 0
