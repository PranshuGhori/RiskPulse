"""ADR-0030's validation run: mechanics on tiny arms, and the criteria's arithmetic."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from riskpulse.retraining.drift_experiment import ExperimentPlan
from riskpulse.retraining.v4_validation import (
    ValidationPlan,
    criteria,
    harmful,
    mcnemar,
    run,
)
from tests.unit.retraining.test_controller import TINY
from tests.unit.retraining.test_drift_experiment import _arm

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def test_mcnemar_is_exact_and_symmetric() -> None:
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(5, 0) == pytest.approx(0.0625)  # 2 * 0.5**5
    assert mcnemar(10, 3) == pytest.approx(0.09228515625)
    assert mcnemar(3, 10) == mcnemar(10, 3)
    assert mcnemar(1200, 1100) == pytest.approx(0.038966849, rel=1e-6)  # large n stays exact


def _outcome(only_old: int, only_new: int, review_fpr: float, decline_fpr: float) -> dict[str, Any]:
    p = mcnemar(only_old, only_new)
    lv = {"only_old": only_old, "only_new": only_new, "p": p,
          "significantly_fewer": p < 0.05 and only_new < only_old,
          "significantly_more": p < 0.05 and only_new > only_old}  # fmt: skip
    return {"paired": {"review": lv, "decline": dict(lv, significantly_fewer=False)},
            "fpr": {"new": {"review": review_fpr, "decline": decline_fpr}}}  # fmt: skip


def test_harm_is_fewer_catches_or_fpr_beyond_g7_tolerance() -> None:
    budgets = {"review": 0.01, "decline": 0.001}
    assert harmful(_outcome(10, 12, 0.0124, 0.00124), budgets) == []  # within 1.25x
    assert harmful(_outcome(40, 10, 0.009, 0.0008), budgets) == [
        "review catches significantly fewer positives"
    ]
    why = harmful(_outcome(10, 10, 0.0126, 0.0008), budgets)
    assert why
    assert why[0].startswith("review FPR")


def _report(*, serving: str, more: bool, promotions: list[dict[str, Any]],
            faults: list[dict[str, Any]]) -> dict[str, Any]:  # fmt: skip
    nov = {"only_old": 1, "only_new": 30, "p": 1e-6, "significantly_more": more}
    strategies = {
        "static": {"decisions": [{"champion_after": "boot"}], "promotions": []},
        "scheduled": {"decisions": [{"champion_after": "boot"}], "promotions": promotions},
        "triggered": {"decisions": [{"champion_after": "boot"}], "promotions": []},
    }
    arm = {"v4": {"strategies": strategies,
                  "a1": {"serving": serving, "bootstrap": "boot",
                         "outcome": {"paired": {"novel_review": nov}}}}}  # fmt: skip
    return {"arms": {"control": arm, "drift": arm}, "faults": faults}


def _faults(x4: str) -> list[dict[str, Any]]:
    out = []
    for kind, arg in (("permuted", 0), ("thresholds", 0.25), ("thresholds", 4.0)):
        status = x4 if arg == 4.0 else "breach"
        out.append({"fault": kind, "arg": arg, "v2": {"status": status},
                    "rolled_back_to_base": status == "breach"})  # fmt: skip
    return out


def test_criteria_adopt_only_when_all_four_hold() -> None:
    plan = ValidationPlan()
    ok = _report(serving="new", more=True, faults=_faults("breach"), promotions=[
        {"day": 154, "rolled_back": False, "harmful": False, "harmful_reasons": []}])  # fmt: skip
    c = criteria(ok, plan)
    assert c["adopt"]
    assert c["decision"].startswith("adopt")
    # Each failure alone keeps v3.
    assert not criteria(_report(serving="boot", more=True, faults=_faults("breach"),
                                promotions=[]), plan)["A1_recovery"]["passed"]  # fmt: skip
    assert not criteria(_report(serving="new", more=False, faults=_faults("breach"),
                                promotions=[]), plan)["adopt"]  # fmt: skip
    harm = [{"day": 105, "rolled_back": False, "harmful": True, "harmful_reasons": ["x"]}]
    c = criteria(_report(serving="new", more=True, faults=_faults("breach"), promotions=harm),
                 plan)  # fmt: skip
    assert not c["A2_no_harmful_promotion"]["passed"]
    assert not c["adopt"]
    false_rb = [{"day": 105, "rolled_back": True, "harmful": False, "harmful_reasons": []}]
    c = criteria(_report(serving="new", more=True, faults=_faults("breach"),
                         promotions=false_rb), plan)  # fmt: skip
    assert not c["A3_no_false_rollback"]["passed"]
    c = criteria(_report(serving="new", more=True, faults=_faults("passed"), promotions=[]), plan)
    assert c["A4_under_flagging_caught"]["required"]["thresholds:4"] is False
    assert c["decision"].startswith("keep v3")


def test_validation_end_to_end_on_tiny_arms(tmp_path: Path) -> None:
    arms = (
        ("control", _arm(tmp_path, "tiny-control")),
        ("drift", _arm(tmp_path, "tiny-drift", drift=[{
            "name": "holiday", "start_day": 9, "end_day": 10,
            "spend_multiplier": 1.25, "ecom_multiplier": 1.3,
        }])),
    )  # fmt: skip
    base = ExperimentPlan(
        arms=arms, bootstrap_day=8, decision_days=(9,), week_starts=(8, 9), bake_days=1,
        benign=(9, 10), harmful_from=9, fault_day=9,
        faults=(("permuted", 0), ("thresholds", 0.25), ("thresholds", 4.0)),
        controller=dataclasses.replace(TINY, triggers=dataclasses.replace(
            TINY.triggers, schedule_days=1, cooldown_days=1)),
    )  # fmt: skip
    plan = ValidationPlan(base=base, end_day=10)
    ledger = tmp_path / "ledger.jsonl"
    out = tmp_path / "report"
    r = run(plan, tmp_path / "data", tmp_path / "runs", out, ledger)
    # Both arms are burned in the ledger, under the candidate policy.
    entries = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(entries) == 2
    assert all(e["policy_version"] == r["policies"]["v4"] for e in entries)
    assert r["policies"]["v4"].startswith("4-")
    assert r["policies"]["v3"].startswith("3-")
    for arm in ("control", "drift"):
        for cfg in ("v4", "v3"):
            res = r["arms"][arm][cfg]
            assert set(res["strategies"]) == {"static", "scheduled", "triggered"}
            for sr in res["strategies"].values():
                for p in sr["promotions"]:  # every promotion was judged against what it replaced
                    assert "harmful" in p
                    assert p["outcome"]["days"] == [p["day"], 10]
    # the candidate's bakes run guard v2 (each card carries validation flag rates)
    for sr in r["arms"]["control"]["v4"]["strategies"].values():
        for p in sr["promotions"]:
            if p["bake"]:
                assert p["bake"]["guard"] == "v2"
    assert {f["fault"] for f in r["faults"]} == {"permuted", "thresholds"}
    wanted = {"A1_recovery", "A2_no_harmful_promotion", "A3_no_false_rollback",
              "A4_under_flagging_caught", "adopt"}  # fmt: skip
    assert set(r["criteria"]) >= wanted
    assert isinstance(r["criteria"]["adopt"], bool)
    saved = json.loads((out / "results.json").read_text())
    assert saved["criteria"]["adopt"] == r["criteria"]["adopt"]
    assert "## Decision:" in (out / "REPORT.md").read_text()
