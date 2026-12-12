from __future__ import annotations

from pathlib import Path

import pytest

from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.ml.registry import (
    MODEL_FILE,
    Registry,
    RegistryConflictError,
    RegistryError,
    Stage,
)


def _card(**kw: object) -> dict[str, object]:
    return {"model": "toy", "feature_spec_version": FEATURE_SPEC_VERSION, **kw}


def test_register_is_content_addressed_and_idempotent(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    a = reg.register({"w": [1, 2, 3]}, _card())
    b = reg.register({"w": [1, 2, 3]}, _card())
    c = reg.register({"w": [9]}, _card())
    assert a.bundle_id == b.bundle_id != c.bundle_id
    assert reg.load(a.bundle_id) == {"w": [1, 2, 3]}
    assert reg.stage_of(a.bundle_id) is Stage.CANDIDATE
    assert not list((tmp_path / "bundles").glob(".staging-*"))


def test_tampered_bundle_is_refused(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    b = reg.register({"w": 1}, _card())
    (b.path / MODEL_FILE).write_bytes(b"not the model")
    with pytest.raises(RegistryError, match="integrity"):
        reg.load(b.bundle_id)


def test_feature_spec_mismatch_is_refused(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    b = reg.register({"w": 1}, _card(feature_spec_version="0-old"))
    with pytest.raises(RegistryError, match="feature spec"):
        reg.load(b.bundle_id)


def test_promote_and_rollback(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    v1 = reg.register({"v": 1}, _card()).bundle_id
    v2 = reg.register({"v": 2}, _card()).bundle_id
    with pytest.raises(RegistryError):
        reg.rollback(reason="nothing yet")
    reg.promote(v1, Stage.CHAMPION, reason="initial")
    reg.promote(v2, Stage.SHADOW, reason="shadow eval")
    assert reg.champion() == v1
    reg.promote(v2, Stage.CHAMPION, reason="beat v1 in shadow")
    assert reg.champion() == v2
    assert reg.stage_of(v1) is Stage.CANDIDATE
    # guardrail breach -> pointer flip back, no retraining
    assert reg.rollback(reason="fpr guardrail") == v1
    assert reg.champion() == v1
    assert reg.stage_of(v1) is Stage.CHAMPION
    assert reg.stage_of(v2) is Stage.CANDIDATE
    # state survives a new process
    assert Registry(tmp_path).champion() == v1
    reasons = [h["reason"] for h in reg.history()]
    assert reasons[-1] == "rollback: fpr guardrail"


def test_conditional_moves_refuse_a_stale_view(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    v1, v2, v3 = (reg.register({"v": i}, _card()).bundle_id for i in (1, 2, 3))
    reg.promote(v1, Stage.CHAMPION)
    reg.promote(v2, Stage.CHAMPION, expected_champion=v1, check_expected=True)
    before = (tmp_path / "registry.json").read_text()
    with pytest.raises(RegistryConflictError):  # someone saw v1, but v2 now serves
        reg.promote(v3, Stage.CHAMPION, expected_champion=v1, check_expected=True)
    with pytest.raises(RegistryConflictError):
        reg.rollback(reason="stale guard", expected_champion=v1, check_expected=True)
    assert (tmp_path / "registry.json").read_text() == before  # nothing written


def test_rollback_refuses_a_target_from_another_feature_spec(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    old = reg.register({"v": 1}, _card(feature_spec_version="2-old")).bundle_id
    new = reg.register({"v": 2}, _card()).bundle_id
    reg.promote(old, Stage.CHAMPION)
    reg.promote(new, Stage.CHAMPION)
    with pytest.raises(RegistryError, match="rollback refused"):
        reg.rollback(reason="guard")
    assert reg.champion() == new
    assert reg.bake() is not None  # left for a person
    assert reg.bake()["status"] == "baking"


def test_bake_lifecycle(tmp_path: Path) -> None:
    reg = Registry(tmp_path)
    v1, v2, v3 = (reg.register({"v": i}, _card()).bundle_id for i in (1, 2, 3))
    assert reg.bake() is None
    reg.promote(v1, Stage.CHAMPION)
    assert reg.bake() is not None  # nothing to compare
    assert reg.bake()["status"] == "passed"
    reg.promote(v2, Stage.CHAMPION)
    bake = reg.bake()
    assert bake is not None  # fmt: skip
    assert (bake["bundle_id"], bake["against"], bake["status"]) == (v2, v1, "baking")
    assert reg.rollback(reason="breach", expected_champion=v2, check_expected=True) == v1
    bake = reg.bake()
    assert bake is not None
    assert bake["status"] == "rolled_back"
    assert not reg.close_bake(v2, evidence={})  # closed already; v1 restored, no new bake
    reg.promote(v3, Stage.CHAMPION)
    assert reg.close_bake(v3, evidence={"rows": 1})
    bake = reg.bake()
    assert bake is not None
    assert bake["status"] == "passed"
    assert reg.history()[-1]["stage"] == "bake_passed"


def test_concurrent_writers_lose_no_update(tmp_path: Path) -> None:
    import threading

    reg = Registry(tmp_path)
    ids = [reg.register({"v": i}, _card()).bundle_id for i in range(20)]

    def promote(b: str) -> None:
        Registry(tmp_path).promote(b, Stage.SHADOW, reason="race")

    threads = [threading.Thread(target=promote, args=(b,)) for b in ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert {h["bundle_id"] for h in reg.history()} == set(ids)
