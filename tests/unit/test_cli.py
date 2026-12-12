"""CLI smoke tests: the documented commands run end to end on tiny data."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from riskpulse.cli import app
from riskpulse.external import registry as ext_registry
from riskpulse.external.ulb import FEATURES, run_ulb
from riskpulse.ml.registry import Registry
from riskpulse.simulator.sinks.parquet import generate_dataset
from tests.helpers import tiny_config

runner = CliRunner()


def _ok(args: list[str]) -> str:
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    return r.output


def test_version() -> None:
    assert _ok(["version"]).strip()


def test_features_train_and_registry_commands(tmp_path: Path) -> None:
    cfg = tiny_config(labels={"delay_median_days": 1.0, "min_delay_hours": 2.0})
    generate_dataset(cfg, tmp_path / "sim")
    out = _ok(["features", "backfill", str(tmp_path / "sim"), "-o", str(tmp_path / "feat")])
    assert json.loads(out)["rows"] > 0

    reg = tmp_path / "reg"
    out = _ok(
        [
            "train", "baselines", str(tmp_path / "feat"), "--report-dir", str(tmp_path / "rep"),
            "--registry", str(reg), "--train", "2:5", "--valid", "5:7", "--test", "8:10",
            "--cutoff", "8", "--n-boot", "5", "--no-ablations", "--policy", "2",
            "--ledger", str(tmp_path / "ledger.jsonl"),
        ]
    )  # fmt: skip
    first = json.loads(out.strip().splitlines()[-1])["bundles"]["champion"]
    assert (tmp_path / "ledger.jsonl").exists()

    # Policy 3 (the default) with hand-given windows and no --stability: refused before any
    # training, never silently combined with the default stability window.
    ledger = (tmp_path / "ledger.jsonl").read_text()
    r = runner.invoke(
        app,
        [
            "train", "baselines", str(tmp_path / "feat"), "--report-dir", str(tmp_path / "v3"),
            "--registry", str(tmp_path / "reg-v3"), "--train", "2:5", "--valid", "5:7",
            "--test", "8:10", "--cutoff", "8", "--ledger", str(tmp_path / "ledger.jsonl"),
        ],
    )  # fmt: skip
    assert r.exit_code != 0
    assert "needs a stability window" in str(r.exception)
    assert (tmp_path / "ledger.jsonl").read_text() == ledger
    assert not (tmp_path / "reg-v3").exists()
    assert (tmp_path / "rep" / "REPORT.md").exists()

    # a second bundle to exercise promotion and rollback through the CLI
    second = Registry(reg).register({"other": 1}, {"model": "x"}).bundle_id
    assert first in _ok(["models", "list", "--registry", str(reg)])
    _ok(["models", "promote", second, "--registry", str(reg), "--reason", "test"])
    assert Registry(reg).champion() == second
    assert first in _ok(["models", "rollback", "--registry", str(reg), "--reason", "guardrail"])
    assert Registry(reg).champion() == first


def test_external_list() -> None:
    out = _ok(["external", "list"])
    for name in ("ulb", "tabformer", "ieee_cis"):
        assert name in out


def test_external_prepare_rejects_unknown(tmp_path: Path) -> None:
    r = runner.invoke(app, ["external", "prepare", "ulb"])
    assert r.exit_code != 0


def test_run_ulb_on_synthetic_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ULB runner on a synthetic file in ULB's column layout (no real data)."""
    rng = np.random.default_rng(0)
    n = 8000
    y = (rng.random(n) < 0.02).astype(int)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=FEATURES[:-1])
    df["V14"] -= 3 * y
    df["Amount"] = rng.lognormal(3, 1, n)
    df["Time"] = np.sort(rng.uniform(0, 172_800, n))
    df["Class"] = pd.Categorical(y.astype(str), categories=["0", "1"], ordered=True)
    d = tmp_path / "ulb"
    d.mkdir()
    df.to_parquet(d / "dataset_1597.pq")
    fake = dataclasses.replace(
        ext_registry.DATASETS["ulb"],
        sha256={"dataset_1597.pq": ext_registry.sha256_of(d / "dataset_1597.pq")},
    )
    monkeypatch.setitem(ext_registry.DATASETS, "ulb", fake)
    r = run_ulb(tmp_path / "report", tmp_path, n_boot=5)
    assert r["positives"] == int(y.sum())
    assert r["models"]["hgb"]["test_ranking"]["pr_auc"]["value"] > 0.2
    assert (tmp_path / "report" / "REPORT.md").read_text().startswith("# Phase 2b")
