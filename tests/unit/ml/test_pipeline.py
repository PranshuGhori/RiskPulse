"""Backfill -> temporal splits -> experiment, end to end on a tiny simulated dataset."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from riskpulse.features.backfill import FEATURES_FILE, backfill, load_features_manifest
from riskpulse.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from riskpulse.ml.data import TemporalSplit, load_split, load_splits, start_ms_of
from riskpulse.ml.experiment import ExperimentConfig, run_experiment
from riskpulse.ml.promotion import POLICY, POLICY_V2, POLICY_V3, policy_version
from riskpulse.ml.registry import Registry
from riskpulse.simulator.sinks.parquet import generate_dataset
from tests.helpers import tiny_config

SPLIT = TemporalSplit((2, 5), (5, 7), (8, 10), 8)
DAY = 86_400_000


@pytest.fixture(scope="module")
def features_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pipeline")
    # Short label delays so a 10-day dataset has matured labels in train and validation.
    cfg = tiny_config(labels={"delay_median_days": 1.0, "min_delay_hours": 2.0})
    generate_dataset(cfg, root / "sim")
    backfill(root / "sim", root / "features")
    return root / "features"


def test_backfill_output(features_dir: Path) -> None:
    man = load_features_manifest(features_dir)
    assert man["feature_spec_version"] == FEATURE_SPEC_VERSION
    t = pq.read_table(features_dir / FEATURES_FILE)
    assert t.num_rows == man["rows"] > 0
    assert t.schema.names[-len(FEATURE_NAMES) :] == list(FEATURE_NAMES)
    ts = t.column("event_ts_ms").to_numpy()
    assert np.all(np.diff(ts) >= 0)  # canonical order
    ids = t.column("txn_id").to_pylist()
    assert list(zip(ts, ids, strict=True)) == sorted(zip(ts, ids, strict=True))  # tie-break
    # labels exist only for transactions that were reported, and never precede them
    lab = t.column("label_ts_ms").to_numpy(zero_copy_only=False)
    has = ~np.isnan(lab.astype(float))
    assert has.any()
    assert np.all(lab[has].astype(np.int64) >= ts[has])


def test_backfill_is_deterministic(features_dir: Path, tmp_path: Path) -> None:
    sim = features_dir.parent / "sim"
    backfill(sim, tmp_path)
    a = pq.read_table(features_dir / FEATURES_FILE)
    b = pq.read_table(tmp_path / FEATURES_FILE)
    assert a.equals(b)


def test_labels_are_as_of_cutoff(features_dir: Path) -> None:
    cutoff = start_ms_of(features_dir) + SPLIT.label_cutoff_day * DAY
    d = load_split(features_dir, "x", (2, 10), cutoff)
    t = pq.read_table(features_dir / FEATURES_FILE, filters=[("day", ">=", 2), ("day", "<", 10)])
    lab = np.asarray(t.column("label_ts_ms").to_pylist(), dtype=object)
    expected = np.array([v is not None and v < cutoff for v in lab], dtype=np.int8)
    assert np.array_equal(d.y_asof, expected)
    assert np.all(d.y_asof <= d.y_eventual)
    assert d.y_eventual.sum() > d.y_asof.sum()  # some labels arrive after the cutoff


def test_negative_downsampling_is_unbiased_and_keeps_positives(features_dir: Path) -> None:
    cutoff = start_ms_of(features_dir) + 8 * DAY
    full = load_split(features_dir, "f", (2, 8), cutoff)
    sub = load_split(features_dir, "s", (2, 8), cutoff, neg_sample_rate=0.25, seed=3)
    assert sub.y_asof.sum() == full.y_asof.sum()
    assert sub.n < 0.4 * full.n
    assert sub.weight.sum() == pytest.approx(full.n, rel=0.05)
    again = load_split(features_dir, "s", (2, 8), cutoff, neg_sample_rate=0.25, seed=3)
    assert np.array_equal(sub.X, again.X)


def test_split_validation() -> None:
    with pytest.raises(ValueError, match="ordered"):
        TemporalSplit((0, 5), (4, 7), (8, 10), 8)
    with pytest.raises(ValueError, match="cutoff"):
        TemporalSplit((0, 5), (5, 7), (8, 10), 9)


def test_splits_do_not_overlap(features_dir: Path) -> None:
    s = load_splits(features_dir, SPLIT)
    assert s["train"].ts_ms.max() < s["valid"].ts_ms.min()
    assert s["valid"].ts_ms.max() < s["test"].ts_ms.min()


def test_experiment_end_to_end(features_dir: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    cfg = ExperimentConfig(split=SPLIT, n_boot=20, n_jobs=1, ledger=str(ledger), policy_major=2)
    r = run_experiment(features_dir, tmp_path / "report", tmp_path / "registry", cfg)
    assert r["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert {"prior", "rules", "logreg", "hgb", "hgb_t0", "isolation_forest"} <= set(r["models"])
    prior = r["models"]["prior"]["test"]["ranking_eventual"]["pr_auc"]["value"]
    assert r["models"]["hgb"]["test"]["ranking_eventual"]["pr_auc"]["value"] > prior
    for model in r["models"].values():
        for op in model["test"]["operating_points"].values():
            assert 0 <= op["eventual_labels"]["fpr"] <= 1
    # ADR-0015: eligible champion, degraded model from the T0-only pool, decision first.
    assert r["champion"] in POLICY.eligible
    assert r["degraded_model"] == "hgb_t0"
    decision = json.loads((tmp_path / "report" / "DECISION.json").read_text())
    assert decision["policy_version"] == policy_version(POLICY_V2) == "2-c6f3f8672e"
    assert decision["champion"]["decided_at"] <= r["ledger"]["at"]
    assert r["ledger"]["already_burned"] is False
    assert set(r["ablations"]) == {"oracle_labels", "naive_random_split", "temporal_reference"}
    assert (tmp_path / "report" / "REPORT.md").read_text().startswith("# Baseline report")
    json.loads((tmp_path / "report" / "metrics.json").read_text())
    reg = Registry(tmp_path / "registry")
    assert reg.champion() == r["registered_bundles"]["champion"]
    assert reg.degraded() == r["registered_bundles"]["degraded"]
    scorer = reg.load(r["registered_bundles"]["champion"])
    test = load_splits(features_dir, SPLIT)["test"]
    p = scorer.predict_proba(test.X)
    assert p.shape == (test.n,)
    assert np.all((p >= 0) & (p <= 1))
    # Re-opening the same test set is recorded as burned.
    r2 = run_experiment(features_dir, tmp_path / "report2", tmp_path / "registry", cfg)
    assert r2["ledger"]["already_burned"] is True
    assert len(ledger.read_text().splitlines()) == 2


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
def test_experiment_with_deep_models_and_ensemble(features_dir: Path, tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    ledger = tmp_path / "ledger.jsonl"
    cfg = ExperimentConfig(
        split=SPLIT, n_boot=20, n_jobs=1, ledger=str(ledger), deep=True, policy_major=2
    )
    r = run_experiment(features_dir, tmp_path / "report", tmp_path / "registry", cfg)
    assert {"mlp", "autoencoder", "ensemble"} <= set(r["models"])
    assert len(r["models"]["mlp"]["selection"]["trials"]) == 3
    sel = r["models"]["ensemble"]["selection"]
    assert set(sel["stacker_coefficients"]) == {"hgb", "mlp", "autoencoder", "intercept"}
    assert sel["valid_pr_auc_kind"].startswith("out-of-fold")
    evb = r["promotion"]["ensemble_vs_best_single"]
    assert evb["best_single_by_pr_auc"] in {"logreg", "hgb", "random_forest", "mlp"}
    # every eligible candidate carries a decision policy; T0-only models never get rules
    assert r["models"]["hgb_t0"]["calibration"]["decision_policy"]["reason"] == (
        "no rules configured"
    )
    assert "enabled" in r["models"]["ensemble"]["calibration"]["decision_policy"]
    nov = r["ablations"]["novelty"]
    assert nov["types"]
    for d in nov["types"].values():
        assert set(d["held_out"]) == {
            "hgb", "mlp", "autoencoder", "ensemble_without_ae", "ensemble",
        }  # fmt: skip
        assert d["train_rows_removed"] >= 0
    text = (tmp_path / "report" / "REPORT.md").read_text()
    assert "Phase 4 networks and stacked ensemble" in text
    assert "Novelty ablation" in text
    assert "novelty ablation" in r["ledger"]["note"]
    # the ablation re-runs alone, reproduces the main run's models, and logs the opening
    from riskpulse.ml.experiment import rerun_novelty

    again = rerun_novelty(features_dir, tmp_path / "report", ledger, n_jobs=1)
    for d in again["types"].values():
        assert all("recall_at_test_fpr_1pct" in v for v in d["held_out"].values())
    assert len(ledger.read_text().splitlines()) == 2
    assert "matched 1% FPR" in (tmp_path / "report" / "REPORT.md").read_text()
    # the registered champion scores, whatever family won
    reg = Registry(tmp_path / "registry")
    scorer = reg.load(r["registered_bundles"]["champion"])
    te = load_splits(features_dir, SPLIT)["test"]
    assert scorer.decide(scorer.predict_proba(te.X), te.X).shape == (te.n,)


# ADR-0020 with windows short enough for the 10-day fixture: same gates, same code path.
TINY_V3 = dataclasses.replace(
    POLICY_V3,
    single_row_warmup=5,
    single_row_calls=50,
    stability_gap_days=0,
    stability_days=1,
    stability_maturity_days=0,
    stability_min_legit_rows=100,
)
SPLIT_V3 = TemporalSplit((2, 5), (5, 7), (8, 10), 8, stability_days=(7, 8))


def test_policy_v3_refuses_a_split_without_a_stability_window(features_dir: Path) -> None:
    cfg = ExperimentConfig(split=SPLIT)  # default policy is v3
    with pytest.raises(ValueError, match="stability window"):
        run_experiment(features_dir, Path("unused"), None, cfg)
    with pytest.raises(ValueError, match="stability window"):
        TemporalSplit((2, 5), (5, 7), (8, 10), 8, stability_days=(6, 9))


def test_experiment_under_policy_v3_records_g6_and_g7(features_dir: Path, tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    cfg = ExperimentConfig(
        split=SPLIT_V3, n_boot=20, n_jobs=1, ledger=str(ledger), run_ablations=False,
        policy_override=TINY_V3,
    )  # fmt: skip
    r = run_experiment(features_dir, tmp_path / "report", tmp_path / "registry", cfg)
    assert "stability" in r["splits"]
    decision = json.loads((tmp_path / "report" / "DECISION.json").read_text())
    assert decision["policy_version"] == policy_version(TINY_V3)
    assert decision["policy_version"].startswith("3-")
    cands = (
        decision["champion"]["details"].get("candidates")
        or decision["champion"]["details"]["challenger_selection"]["details"]["candidates"]
    )
    for c in cands.values():
        gates = c["serving"]
        assert set(gates) >= {"G5_serving", "G6_single_row", "G7_threshold_stability"}
        assert gates["G6_single_row"]["engine"] in {"native", "python"}
        g7 = gates["G7_threshold_stability"]
        assert g7["evaluable"] is True
        assert g7["legit_rows_asof"] >= 100
        assert gates["passed"] == all(
            gates[g]["passed"] for g in ("G5_serving", "G6_single_row", "G7_threshold_stability")
        )
    assert r["ledger"]["policy_version"] == policy_version(TINY_V3)
