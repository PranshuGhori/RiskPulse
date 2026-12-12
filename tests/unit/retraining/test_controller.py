from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from riskpulse.features.backfill import MANIFEST_FILE
from riskpulse.ml.data import TemporalSplit
from riskpulse.ml.promotion import POLICIES
from riskpulse.ml.registry import Registry
from riskpulse.retraining.canary import GuardrailConfig
from riskpulse.retraining.controller import (
    LOG_FILE,
    ControllerConfig,
    RollingLayout,
    TrainCache,
    TriggerConfig,
    read_log,
    step,
    wants_retrain,
)
from tests.unit.ml.test_pipeline import TINY_V3

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# Policy v3's code path with windows that fit the 10-day fixture: decisions on days 8 and 9.
# G7's tolerance is opened up for the mechanics tests only: at the fixture's size the
# decline level counts a handful of rows (test_strict_policy_can_select_nothing keeps it).
MECHANICS_POLICY = dataclasses.replace(TINY_V3, stability_fpr_ratio_max=1e6)
TINY = ControllerConfig(
    families=("logreg", "hgb"),
    n_jobs=1,
    n_boot=20,
    layout=RollingLayout(train_days=3, valid_days=2, burn_in_days=1),
    triggers=TriggerConfig(
        schedule_days=1, cooldown_days=1, drift_window_days=2, label_horizon_days=1,
        min_positives=1,
    ),
    guardrails=GuardrailConfig(min_rows=100, check_every=100, bake_rows=1_000),
    policy_override=MECHANICS_POLICY,
)  # fmt: skip


def test_rolling_layout_is_policy_v3_anchored_at_the_decision_day() -> None:
    v3 = POLICIES[3]
    lay = RollingLayout(burn_in_days=7)
    got, want = lay.split(63, v3), TemporalSplit.policy_v3()  # the pre-registered layout
    for f in ("train_days", "valid_days", "stability_days", "label_cutoff_day"):
        assert getattr(got, f) == getattr(want, f)
    assert RollingLayout().first_day(v3) == 91  # 35-day burn-in (OI-10) + 56
    with pytest.raises(ValueError, match="burn-in"):
        RollingLayout().split(90, v3)
    s = RollingLayout().split(98, v3)
    assert (s.train_days, s.valid_days, s.stability_days, s.label_cutoff_day) == (
        (42, 70), (70, 77), (84, 91), 98,
    )  # fmt: skip


def test_strategies() -> None:
    t = {
        "cooldown": {"active": False},
        "schedule": {"fired": True},
        "drift": {"fired": False},
        "performance": {"fired": True},
    }
    assert wants_retrain("static", t) == (False, [])
    assert wants_retrain("scheduled", t) == (True, ["schedule"])
    assert wants_retrain("triggered", t) == (True, ["performance"])
    assert wants_retrain("triggered", {**t, "cooldown": {"active": True}}) == (False, [])
    with pytest.raises(ValueError, match="strategy"):
        wants_retrain("sometimes", t)


@pytest.fixture(scope="module")
def cache() -> TrainCache:
    return {}


def test_bootstrap_then_decisions(features_dir: Path, tmp_path: Path, cache: TrainCache) -> None:
    root = tmp_path / "registry"
    r0 = step(features_dir, root, 8, strategy="static", cfg=TINY, cache=cache)
    assert r0["fired"] == ["bootstrap"]
    assert r0["attempted"]
    assert r0["outcome"] == "promoted", r0.get("decision")
    reg = Registry(root)
    champion = reg.champion()
    assert champion == r0["promoted"]
    assert reg.degraded() is not None
    card = reg.get(champion).card
    assert card["controller"] == {"as_of_day": 8, "strategy": "static", "fired": ["bootstrap"]}
    ref = card["monitoring_reference"]
    assert ref["label_horizon_days"] == 1
    assert 0 <= ref["review_recall"] <= 1
    assert card["reference_profile"]["feature_spec_version"] == card["feature_spec_version"]
    assert card["split"]["label_cutoff_day"] == 8
    assert card["test_metrics"] is None
    bake = reg.bake()
    assert bake is not None  # first champion: nothing to bake
    assert bake["status"] == "passed"

    # Static never retrains; the triggers are still measured and logged with evidence.
    r1 = step(features_dir, root, 9, strategy="static", cfg=TINY, cache=cache)
    assert (r1["attempted"], r1["outcome"]) == (False, "no_retrain")
    trig = r1["triggers"]
    assert trig["drift"]["evaluable"]
    assert trig["drift"]["window_days"] == [7, 9]
    assert trig["schedule"] == {"fired": True, "last_attempt_day": 8}
    assert trig["performance"]["cohort_days"] == [7, 8]
    assert reg.champion() == champion

    # Scheduled retrains at day 9; whatever policy v3 decides is recorded with its gates.
    r2 = step(features_dir, root, 9, strategy="scheduled", cfg=TINY, cache=cache)
    assert r2["attempted"]
    assert r2["fired"] == ["schedule"]
    assert r2["outcome"] in {"promoted", "kept_incumbent", "shadow_breach"}
    assert r2["decision"]["policy_version"].startswith("3-")
    if r2["outcome"] == "promoted":
        assert "shadow" in r2
        assert r2["shadow"]["status"] != "breach"
        bake = reg.bake()
        assert bake is not None
        assert (bake["status"], bake["against"]) == ("baking", champion)
    log = read_log(root)
    assert [x["as_of_day"] for x in log] == [8, 9, 9]
    assert all(json.loads(line) for line in (root / LOG_FILE).read_text().splitlines())


def test_cooldown_blocks_every_trigger(
    features_dir: Path, tmp_path: Path, cache: TrainCache
) -> None:
    cfg = dataclasses.replace(TINY, triggers=dataclasses.replace(TINY.triggers, cooldown_days=5))
    root = tmp_path / "registry"
    step(features_dir, root, 8, strategy="scheduled", cfg=cfg, cache=cache)
    r = step(features_dir, root, 9, strategy="scheduled", cfg=cfg, cache=cache)
    assert r["triggers"]["cooldown"]["active"]
    assert r["outcome"] == "no_retrain"


def test_training_is_cached_per_dataset_and_day(
    features_dir: Path, tmp_path: Path, cache: TrainCache
) -> None:
    calls: list[Any] = []
    import riskpulse.ml.experiment as exp

    real = exp.train_candidates

    def spy(*a: Any, **k: Any) -> Any:
        calls.append(a)
        return real(*a, **k)

    step(features_dir, tmp_path / "a", 8, strategy="static", cfg=TINY, cache=cache)
    exp.train_candidates = spy  # type: ignore[assignment]
    try:
        r = step(features_dir, tmp_path / "b", 8, strategy="static", cfg=TINY, cache=cache)
    finally:
        exp.train_candidates = real  # type: ignore[assignment]
    assert calls == []  # same dataset and day: the cached candidates are reused
    assert r["promoted"] == read_log(tmp_path / "a")[0]["promoted"]  # same bytes, same id


def test_refuses_features_from_another_spec(features_dir: Path, tmp_path: Path) -> None:
    import shutil

    other = tmp_path / "features"
    shutil.copytree(features_dir, other)
    man = json.loads((other / MANIFEST_FILE).read_text())
    man["feature_spec_version"] = "2-old"
    (other / MANIFEST_FILE).write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match="re-run the backfill"):
        step(other, tmp_path / "r", 8, strategy="static", cfg=TINY)


def test_strict_policy_can_select_nothing(
    features_dir: Path, tmp_path: Path, cache: TrainCache
) -> None:
    cfg = dataclasses.replace(TINY, policy_override=TINY_V3)
    root = tmp_path / "registry"
    r = step(features_dir, root, 8, strategy="static", cfg=cfg)
    assert r["attempted"]
    assert r["fired"] == ["bootstrap"]
    if r["outcome"] == "no_champion":  # G7 at this size: nothing serves, nothing is faked
        assert Registry(root).champion() is None
        assert r["decision"]["champion"]["selected"] is None
    assert read_log(root)[-1]["outcome"] == r["outcome"]
