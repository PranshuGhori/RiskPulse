"""Bake guard and scorer hot reload against real bundles, without Kafka (ADR-0026)."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import pytest

from riskpulse.ml.registry import MODEL_FILE, Registry, Stage
from riskpulse.online.scoring import DECISIONS, Models, ScoringCore, ScoringWorker
from riskpulse.retraining.canary import GuardrailConfig
from riskpulse.retraining.controller import features_of_day, step
from riskpulse.retraining.faults import scaled_thresholds
from riskpulse.retraining.guard import BakeGuard
from tests.unit.retraining.test_controller import TINY

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
GUARD = GuardrailConfig(min_rows=500, check_every=250, bake_rows=2_000)


@pytest.fixture(scope="module")
def base_registry(features_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("guard") / "registry"
    r = step(features_dir, root, 8, strategy="static", cfg=TINY)
    assert r["outcome"] == "promoted"
    return root


@pytest.fixture
def registry(base_registry: Path, tmp_path: Path) -> Path:
    root = tmp_path / "registry"
    shutil.copytree(base_registry, root)
    return root


class Msg:
    def __init__(self, body: dict[str, Any]) -> None:
        self._v = orjson.dumps(body)

    def error(self) -> None:
        return None

    def value(self) -> bytes:
        return self._v


def _scored(
    scorer: Any, model_id: str, X: np.ndarray, *, degraded: bool = False, replayed: bool = False
) -> list[Msg]:
    """``txn.scored`` payloads as the scorer writes them (the fields the guard reads)."""
    p = scorer.predict_proba(X)
    codes = scorer.decide(p, X)
    return [
        Msg(
            {
                "model_version": model_id,
                "degraded": degraded,
                "replayed": replayed,
                "score": float(p[i]),
                "decision": DECISIONS[int(codes[i])].value,
                "features": X[i].tolist(),
            }
        )
        for i in range(len(X))
    ]


def _promote(reg: Registry, scorer: Any, why: str) -> str:
    b = reg.register(scorer, {**reg.get(reg.champion() or "").card, "model": why})
    reg.promote(b.bundle_id, Stage.CHAMPION, reason=why)
    return b.bundle_id


def _guard(registry: Path) -> BakeGuard:
    return BakeGuard(bootstrap="127.0.0.1:9", registry=registry, cfg=GUARD, engine="python")


def test_guard_rolls_back_a_broken_promotion(registry: Path, features_dir: Path) -> None:
    reg = Registry(registry)
    good = reg.champion()
    assert good is not None
    bad_scorer = scaled_thresholds(reg.load(good), 0.2)  # flags far more than it should
    bad = _promote(reg, bad_scorer, "fault: thresholds x0.2")
    g = _guard(registry)
    g.refresh()
    assert g.watching == bad
    X = features_of_day(features_dir, 9)
    noise = (
        _scored(reg.load(good), good, X[:100])
        + _scored(bad_scorer, bad, X[:100], degraded=True)
        + _scored(bad_scorer, bad, X[:100], replayed=True)
    )
    # other models' rows, degraded rows and redeliveries (counted at first delivery) are not
    # evidence
    assert g.process(noise) is None
    verdict = None
    for i in range(0, len(X), 250):
        verdict = g.process(_scored(bad_scorer, bad, X[i : i + 250]))
        if g.watching is None:
            break
    assert verdict is not None
    assert verdict.status == "breach"
    assert verdict.rows < 1_000  # caught at an early check point
    assert reg.champion() == good
    bake = reg.bake()
    assert bake is not None
    assert bake["status"] == "rolled_back"
    assert g.outcomes[-1]["outcome"] == "rolled_back"
    assert g.outcomes[-1]["restored"] == good
    g.refresh()  # the rollback opened no bake: nothing to watch, no rollback of the rollback
    assert g.watching is None


def test_guard_passes_a_sound_promotion(registry: Path, features_dir: Path) -> None:
    reg = Registry(registry)
    old = reg.champion()
    assert old is not None
    twin = scaled_thresholds(reg.load(old), 1.0 + 1e-9)  # same behaviour, other bytes
    new = _promote(reg, twin, "sound")
    g = _guard(registry)
    g.refresh()
    X = np.concatenate([features_of_day(features_dir, d) for d in (8, 9)])
    for i in range(0, len(X), 250):
        g.process(_scored(twin, new, X[i : i + 250]))
        if g.watching is None:
            break
    assert g.outcomes[-1]["outcome"] == "passed"
    assert reg.champion() == new
    bake = reg.bake()
    assert bake is not None
    assert bake["status"] == "passed"
    assert bake["evidence"]["rows"] >= GUARD.bake_rows


def test_guard_does_not_roll_back_a_champion_it_was_not_watching(
    registry: Path, features_dir: Path
) -> None:
    reg = Registry(registry)
    first = reg.champion()
    assert first is not None
    base = reg.load(first)
    bad_scorer = scaled_thresholds(base, 0.2)
    bad = _promote(reg, bad_scorer, "fault")
    g = _guard(registry)
    g.refresh()
    newer = _promote(reg, scaled_thresholds(base, 1.0 + 2e-9), "operator replaced it")
    X = features_of_day(features_dir, 9)
    for i in range(0, len(X), 250):
        g.process(_scored(bad_scorer, bad, X[i : i + 250]))
        if g.watching is None:
            break
    assert g.outcomes[-1]["outcome"] == "rollback_refused"  # conditional rollback: conflict
    assert reg.champion() == newer


# ----------------------------------------------------------------------- scorer hot reload
def _worker(registry: Path) -> ScoringWorker:
    """A worker without Kafka or Redis: only what ``maybe_reload`` touches."""
    w = ScoringWorker.__new__(ScoringWorker)
    w.models = Models.from_registry(registry, "python")
    w.registry, w.engine, w.drift_window, w.reload_every_s = registry, "python", 1_000, 0.0
    w._pointer = (w.models.champion_id, w.models.degraded_id)
    w._failed_pointer = None
    w._last_check = time.monotonic()
    w.core = ScoringCore(None, w.models, None, w._drift_for(w.models))  # type: ignore[arg-type]
    return w


def test_scorer_follows_the_pointer_and_survives_a_bad_one(registry: Path) -> None:
    w = _worker(registry)
    reg = Registry(registry)
    first = w.models.champion_id
    assert not w.maybe_reload(force=True)  # pointer unchanged
    twin = _promote(reg, scaled_thresholds(reg.load(first), 1.0 + 1e-9), "twin")
    assert w.maybe_reload(force=True)
    assert w.models.champion_id == twin
    assert w.core.models is w.models
    # A champion that cannot load (corrupted on disk) must not stop serving.
    broken = _promote(reg, scaled_thresholds(reg.load(first), 1.0 + 3e-9), "corrupted")
    (registry / "bundles" / broken / MODEL_FILE).write_bytes(b"garbage")
    assert not w.maybe_reload(force=True)
    assert w.models.champion_id == twin  # still serving the last good pair
    assert w._failed_pointer == (broken, w.models.degraded_id)
    assert not w.maybe_reload(force=True)  # not retried until the pointer moves
    assert reg.rollback(reason="corrupted bundle") == twin
    assert not w.maybe_reload(force=True)  # back on the pair it never stopped serving
    assert w.models.champion_id == twin
    third = _promote(reg, scaled_thresholds(reg.load(first), 1.0 + 4e-9), "fixed")
    assert w.maybe_reload(force=True)  # a new pointer is tried again
    assert w.models.champion_id == third
    assert w._failed_pointer is None


def test_reload_interval_is_respected(registry: Path) -> None:
    w = _worker(registry)
    w.reload_every_s = 3600.0
    reg = Registry(registry)
    _promote(reg, scaled_thresholds(reg.load(w.models.champion_id), 1.0 + 1e-9), "twin")
    assert not w.maybe_reload()  # too soon: no registry read at all


def test_guard_v2_uses_both_cards_and_falls_back_loudly(registry: Path) -> None:
    from riskpulse.retraining.anchored import AnchoredCanary, AnchoredConfig
    from riskpulse.retraining.canary import PairedCanary

    reg = Registry(registry)
    old = reg.champion()
    assert old is not None
    assert reg.get(old).card["reference_profile"]["flag_rates"]  # controller cards carry it
    new = _promote(reg, scaled_thresholds(reg.load(old), 1.0 + 1e-9), "sound")
    v2 = BakeGuard(bootstrap="127.0.0.1:9", registry=registry, cfg=GUARD, engine="python",
                   anchored=AnchoredConfig())  # fmt: skip
    v2.refresh()
    assert v2.watching == new
    assert isinstance(v2.canary, AnchoredCanary)
    assert v2.canary.anchors["new"] == v2.canary.anchors["ref"]  # same card, same rates
    v1 = _guard(registry)
    v1.refresh()
    assert type(v1.canary) is PairedCanary  # guard v2 is opt-in (ADR-0028 is proposed)
    # a card without validation flag rates cannot anchor: paired band only, and it says so
    bare = reg.register(scaled_thresholds(reg.load(old), 1.0 + 2e-9),
                        {"model": "bare", "feature_spec_version": reg.get(old).card[
                            "feature_spec_version"]})  # fmt: skip
    reg.promote(bare.bundle_id, Stage.CHAMPION, reason="no profile")
    v2.refresh()
    assert v2.watching == bare.bundle_id
    assert type(v2.canary) is PairedCanary
