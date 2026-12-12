"""``scripts/verify_records.py`` passes on the repository and fails on a tampered copy."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "verify_records", REPO / "scripts/verify_records.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy(tmp: Path, mod: ModuleType) -> None:
    paths = {m for m, _ in mod.MANIFESTS} | {m for m, _, _ in mod.BARE} | {mod.LEDGER}
    for manifest, _ in mod.MANIFESTS:
        for line in (REPO / manifest).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                paths.add(line.split(maxsplit=1)[1])
    paths |= {rel for _, rel, _ in mod.BARE}
    for rel in paths:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, tmp / rel)


def test_repository_records_verify() -> None:
    mod = _load()
    assert mod.check_manifests() == []
    assert mod.check_ledger() == []


def test_tampering_is_detected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load()
    _copy(tmp_path, mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    assert mod.check_manifests() == []
    # appending after a hashed ADR prefix is allowed ...
    adr = tmp_path / "docs/adr/0027-controlled-drift-experiment.md"
    adr.write_bytes(adr.read_bytes() + b"\nappended result\n")
    assert mod.check_manifests() == []
    # ... editing inside it, or a hashed config, is not
    adr.write_bytes(b"X" + adr.read_bytes()[1:])
    cfg = tmp_path / "configs/simulator/exp8-drift.yaml"
    cfg.write_text(cfg.read_text().replace("20261214", "20261215"))
    errors = mod.check_manifests()
    assert any("0027-controlled" in e for e in errors)
    assert any("exp8-drift.yaml" in e for e in errors)
    # a reopened set without already_burned is flagged
    ledger = tmp_path / mod.LEDGER
    first = ledger.read_text().splitlines()[0]
    ledger.write_text(
        ledger.read_text()
        + first.replace('"already_burned": true', '"already_burned": false')
        + "\n"
    )
    assert any("reopened" in e for e in mod.check_ledger())
