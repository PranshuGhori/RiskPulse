from __future__ import annotations

from pathlib import Path

import pytest

from riskpulse.features.spec import FEATURE_SPEC_VERSION
from riskpulse.ml.registry import MODEL_FILE, Registry, RegistryError, Stage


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
