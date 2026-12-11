"""Backfill -> temporal splits -> experiment, end to end on a tiny simulated dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from riskpulse.features.backfill import FEATURES_FILE, backfill, load_features_manifest
from riskpulse.features.spec import FEATURE_NAMES, FEATURE_SPEC_VERSION
from riskpulse.ml.data import TemporalSplit, load_split, load_splits, start_ms_of
from riskpulse.ml.experiment import ExperimentConfig, run_experiment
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
    cfg = ExperimentConfig(split=SPLIT, n_boot=20, n_jobs=1)
    r = run_experiment(features_dir, tmp_path / "report", tmp_path / "registry", cfg)
    assert r["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert {"prior", "rules", "logreg", "hgb", "hgb_t0", "isolation_forest"} <= set(r["models"])
    prior = r["models"]["prior"]["test"]["ranking_eventual"]["pr_auc"]["value"]
    assert r["models"]["hgb"]["test"]["ranking_eventual"]["pr_auc"]["value"] > prior
    for model in r["models"].values():
        for op in model["test"]["operating_points"].values():
            assert 0 <= op["eventual_labels"]["fpr"] <= 1
    assert r["champion"] != "prior"
    assert set(r["ablations"]) == {"oracle_labels", "naive_random_split", "temporal_reference"}
    assert (tmp_path / "report" / "REPORT.md").read_text().startswith("# Phase 2")
    json.loads((tmp_path / "report" / "metrics.json").read_text())
    reg = Registry(tmp_path / "registry")
    assert reg.champion() == r["registered_bundle"]
    scorer = reg.load(r["registered_bundle"])
    test = load_splits(features_dir, SPLIT)["test"]
    p = scorer.predict_proba(test.X)
    assert p.shape == (test.n,)
    assert np.all((p >= 0) & (p <= 1))
