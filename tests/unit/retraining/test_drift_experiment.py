"""The drift experiment's whole pipeline on a 10-day pair of arms (ADR-0027 mechanics)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from riskpulse.retraining.drift_experiment import ExperimentPlan, run
from riskpulse.retraining.svg import line_chart
from tests.helpers import tiny_config
from tests.unit.retraining.test_controller import TINY

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _arm(tmp: Path, name: str, **kw: object) -> str:
    cfg = tiny_config(name=name, labels={"delay_median_days": 1.0, "min_delay_hours": 2.0}, **kw)
    path = tmp / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    return str(path)


def test_experiment_end_to_end(tmp_path: Path) -> None:
    arms = (
        ("control", _arm(tmp_path, "tiny-control")),
        ("drift", _arm(tmp_path, "tiny-drift", drift=[{
            "name": "holiday", "start_day": 9, "end_day": 10,
            "spend_multiplier": 1.25, "ecom_multiplier": 1.3,
        }])),
    )  # fmt: skip
    plan = ExperimentPlan(
        arms=arms, bootstrap_day=8, decision_days=(9,), week_starts=(8, 9), bake_days=1,
        benign=(9, 10), harmful_from=9, fault_day=9,
        faults=(("permuted", 0), ("thresholds", 0.25), ("thresholds", 1.0001)),
        controller=dataclasses.replace(TINY, triggers=dataclasses.replace(
            TINY.triggers, schedule_days=1, cooldown_days=1)),
    )  # fmt: skip
    out = tmp_path / "report"
    r = run(plan, tmp_path / "data", tmp_path / "runs", out)
    # Same data before the drift: one bootstrap champion for every arm and strategy.
    assert r["bootstrap_identical"], r["bootstrap_champions"]
    for arm in ("control", "drift"):
        st = r["arms"][arm]["strategies"]
        assert set(st) == {"static", "scheduled", "triggered"}
        assert st["static"]["decisions"][1]["outcome"] == "no_retrain"
        assert st["scheduled"]["decisions"][1]["attempted"]
        weeks = st["static"]["weeks"]
        assert [w["start"] for w in weeks] == [8, 9]
        assert 0 <= weeks[0]["eventual"]["review_recall"]["rate"] <= 1
        ci = weeks[0]["eventual"]["review_recall"]["ci95"]
        assert ci[0] <= weeks[0]["eventual"]["review_recall"]["rate"] <= ci[1]
    faults = {(f["fault"], f["arg"]): f for f in r["faults"]}
    assert faults[("thresholds", 0.25)]["status"] == "breach"
    assert faults[("thresholds", 0.25)]["rolled_back_to_base"]
    assert faults[("thresholds", 1.0001)]["status"] != "breach"  # inside the band
    saved = json.loads((out / "results.json").read_text())
    assert saved["bootstrap_champions"] == r["bootstrap_champions"]
    report = (out / "REPORT.md").read_text()
    assert "## Arm `drift`" in report
    assert "Fault injection" in report
    for chart in ("drift-review-recall.svg", "control-review-fpr.svg"):
        assert (out / chart).read_text().startswith("<svg")
    # A second run over the same data reuses the datasets and reaches the same decisions.
    r2 = run(plan, tmp_path / "data", tmp_path / "runs2", tmp_path / "report2")
    assert r2["bootstrap_champions"] == r["bootstrap_champions"]
    for arm in ("control", "drift"):
        for s in ("static", "scheduled", "triggered"):
            a = [
                (d["outcome"], d["champion_after"])
                for d in r["arms"][arm]["strategies"][s]["decisions"]
            ]
            b = [
                (d["outcome"], d["champion_after"])
                for d in r2["arms"][arm]["strategies"][s]["decisions"]
            ]
            assert a == b


def test_svg_is_deterministic_and_breaks_on_none() -> None:
    s = {"a": [(1, 0.5), (2, None), (3, 0.7), (4, 0.8)], "b": [(1, 0.1), (4, 0.2)]}
    one = line_chart(s, title="t", xlabel="x", ylabel="y", markers=[(2, "m")], bands=[(2, 3, "b")])
    assert one == line_chart(s, title="t", xlabel="x", ylabel="y", markers=[(2, "m")],
                             bands=[(2, 3, "b")])  # fmt: skip
    assert one.count("<polyline") == 2  # "a" is broken in two; its first piece is one point
