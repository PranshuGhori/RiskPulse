"""File-system model registry: immutable bundles, stage pointers, atomic rollback (ADR-0007).

Layout::

    <root>/
      bundles/<bundle_id>/model.joblib   # scorer + calibrator, joblib-pickled
      bundles/<bundle_id>/model_card.json
      registry.json                      # stages + history, replaced atomically

``bundle_id`` is the SHA-256 of ``model.joblib`` (truncated), so a bundle cannot change
without changing its identity. Loading re-hashes the file and refuses a mismatch. It also
refuses a bundle whose ``feature_spec_version`` differs from the running code's.

**Pickle safety.** joblib/pickle executes code on load. Bundles are loaded only from this
registry, which only our training jobs write, and only after the hash check. A bundle
from anywhere else must never be loaded. Phase 4 networks are stored as plain NumPy weights
inside the bundle (ADR-0018), so serving never needs TensorFlow. The C++ engine compiles
from the loaded bundle (ADR-0019), and the SageMaker container loads the same bundles
through this registry, hash check first (ADR-0029): one format, one parity contract.

Promotion and rollback only rewrite ``registry.json`` (write to a temp file, then
``os.replace``, which is atomic on POSIX), so a crash cannot leave a half-updated pointer.
Rollback is a pointer flip to the previous champion: no retraining, no file copies.

**Several writers (ADR-0026).** The retraining controller, the bake guard and an operator
can all move the pointer. Every read-modify-write holds an exclusive ``flock`` on
``.lock``, and pointer moves can be made conditional on the champion the caller saw
(``expected_champion``), so a guard can never roll back a champion it was not watching.
Rollback refuses a target from another feature spec: the scorers could not load it.

**Bake state.** Promoting a champion opens a bake (``state["bake"]``): the new champion,
the one it replaced, and a status the guard moves to ``passed`` or ``rolled_back``. A
rollback never opens a bake, so the guard cannot roll back a rollback.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import joblib

from riskpulse.features.spec import FEATURE_SPEC_VERSION

MODEL_FILE = "model.joblib"
CARD_FILE = "model_card.json"
REGISTRY_FILE = "registry.json"


class Stage(StrEnum):
    CANDIDATE = "candidate"
    SHADOW = "shadow"
    CHAMPION = "champion"
    DEGRADED = "degraded"  # T0-only fallback served while Redis is unavailable (ADR-0017)


class RegistryError(RuntimeError):
    pass


class RegistryConflictError(RegistryError):
    """The champion changed since the caller looked; nothing was written."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class Bundle:
    bundle_id: str
    path: Path
    card: dict[str, Any]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Registry:
    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "bundles").mkdir(parents=True, exist_ok=True)
        self._path = root / REGISTRY_FILE

    # ------------------------------------------------------------------ state
    def _state(self) -> dict[str, Any]:
        if not self._path.exists():
            return {"stages": {}, "history": []}
        data: dict[str, Any] = json.loads(self._path.read_text("utf-8"))
        return data

    def _commit(self, state: dict[str, Any]) -> None:
        _atomic_write_json(self._path, state)

    @contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        """Exclusive read-modify-write of ``registry.json`` across processes."""
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield self._state()
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    @staticmethod
    def _check_expected(state: dict[str, Any], expected: str | None, *, given: bool) -> None:
        if given and state.get("champion") != expected:
            raise RegistryConflictError(
                f"champion is {state.get('champion')}, caller expected {expected}"
            )

    # ------------------------------------------------------------------ bundles
    def register(self, scorer: Any, card: dict[str, Any]) -> Bundle:
        """Persist ``scorer`` with its model card. Idempotent for identical bytes."""
        staging = Path(tempfile.mkdtemp(dir=self.root / "bundles", prefix=".staging-"))
        try:
            joblib.dump(scorer, staging / MODEL_FILE, compress=3)
            digest = _sha256(staging / MODEL_FILE)
            bundle_id = digest[:16]
            full_card = {
                **card,
                "bundle_id": bundle_id,
                "sha256": digest,
                "feature_spec_version": card.get("feature_spec_version", FEATURE_SPEC_VERSION),
                "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            (staging / CARD_FILE).write_text(
                json.dumps(full_card, indent=2, sort_keys=True, default=str) + "\n", "utf-8"
            )
            final = self.root / "bundles" / bundle_id
            if final.exists():  # identical model already registered
                return self.get(bundle_id)
            staging.rename(final)
        finally:
            if staging.exists():
                for p in staging.iterdir():
                    p.unlink()
                staging.rmdir()
        with self._locked() as state:
            state["stages"].setdefault(bundle_id, Stage.CANDIDATE.value)
            self._commit(state)
        return Bundle(bundle_id, final, full_card)

    def get(self, bundle_id: str) -> Bundle:
        path = self.root / "bundles" / bundle_id
        if not (path / CARD_FILE).exists():
            raise RegistryError(f"unknown bundle {bundle_id}")
        return Bundle(bundle_id, path, json.loads((path / CARD_FILE).read_text("utf-8")))

    def load(self, bundle_id: str, *, expected_spec: str = FEATURE_SPEC_VERSION) -> Any:
        b = self.get(bundle_id)
        digest = _sha256(b.path / MODEL_FILE)
        if digest != b.card["sha256"] or not digest.startswith(bundle_id):
            raise RegistryError(f"bundle {bundle_id} failed integrity check")
        if b.card["feature_spec_version"] != expected_spec:
            raise RegistryError(
                f"bundle {bundle_id} expects feature spec {b.card['feature_spec_version']}, "
                f"runtime provides {expected_spec}"
            )
        return joblib.load(b.path / MODEL_FILE)

    # ------------------------------------------------------------------ stages
    def stage_of(self, bundle_id: str) -> Stage | None:
        s = self._state()["stages"].get(bundle_id)
        return Stage(s) if s else None

    def champion(self) -> str | None:
        return self._state().get("champion")

    def degraded(self) -> str | None:
        return self._state().get("degraded")

    def bake(self) -> dict[str, Any] | None:
        """The open or last bake (ADR-0026), or None if no champion was ever promoted."""
        b: dict[str, Any] | None = self._state().get("bake")
        return b

    def promote(
        self,
        bundle_id: str,
        stage: Stage,
        *,
        reason: str = "",
        expected_champion: str | None = None,
        check_expected: bool = False,
    ) -> None:
        """Move ``bundle_id`` to ``stage``. With ``check_expected``, only if the champion is
        still ``expected_champion`` (else :class:`RegistryConflictError`, nothing written)."""
        self.get(bundle_id)  # must exist
        with self._locked() as state:
            self._check_expected(state, expected_champion, given=check_expected)
            event: dict[str, str | None] = {
                "at": _now(),
                "bundle_id": bundle_id,
                "stage": stage.value,
                "reason": reason,
            }
            if stage is Stage.CHAMPION:
                previous: str | None = state.get("champion")
                if previous == bundle_id:
                    return
                if previous:
                    state["stages"][previous] = Stage.CANDIDATE.value
                    state.setdefault("champion_history", []).append(previous)
                state["champion"] = bundle_id
                event["previous"] = previous
                state["bake"] = {
                    "bundle_id": bundle_id,
                    "against": previous,
                    "status": "baking" if previous else "passed",
                    "opened_at": event["at"],
                    "reason": "first champion: nothing to compare with" if not previous else "",
                }
            if stage is Stage.DEGRADED:
                prev_degraded: str | None = state.get("degraded")
                if prev_degraded == bundle_id:
                    return
                if prev_degraded:
                    state["stages"][prev_degraded] = Stage.CANDIDATE.value
                state["degraded"] = bundle_id
                event["previous"] = prev_degraded
            state["stages"][bundle_id] = stage.value
            state["history"].append(event)
            self._commit(state)

    def rollback(
        self,
        *,
        reason: str,
        expected_champion: str | None = None,
        check_expected: bool = False,
        expected_spec: str = FEATURE_SPEC_VERSION,
    ) -> str:
        """Restore the previous champion. Returns the bundle now serving.

        Refuses (nothing written) when there is no previous champion, when the champion is
        not ``expected_champion`` (with ``check_expected``), or when the previous champion
        was built for another feature spec, which the scorers could not load.
        """
        with self._locked() as state:
            self._check_expected(state, expected_champion, given=check_expected)
            history: list[str] = state.get("champion_history", [])
            current = state.get("champion")
            if not history:
                raise RegistryError("no previous champion to roll back to")
            restored = history[-1]
            spec = self.get(restored).card.get("feature_spec_version")
            if spec != expected_spec:
                raise RegistryError(
                    f"previous champion {restored} expects feature spec {spec}, serving needs "
                    f"{expected_spec}: rollback refused"
                )
            history.pop()
            if current:
                state["stages"][current] = Stage.CANDIDATE.value
            state["champion"] = restored
            state["stages"][restored] = Stage.CHAMPION.value
            at = _now()
            state["history"].append(
                {
                    "at": at,
                    "bundle_id": restored,
                    "stage": Stage.CHAMPION.value,
                    "reason": f"rollback: {reason}",
                    "previous": current,
                }
            )
            bake = state.get("bake")
            if bake and bake.get("bundle_id") == current and bake.get("status") == "baking":
                bake.update(status="rolled_back", closed_at=at, reason=reason)
            self._commit(state)
            return restored

    def close_bake(self, bundle_id: str, *, evidence: dict[str, Any]) -> bool:
        """Mark ``bundle_id``'s bake passed. False if it is no longer the baking champion."""
        with self._locked() as state:
            bake = state.get("bake")
            if not bake or bake.get("bundle_id") != bundle_id or bake.get("status") != "baking":
                return False
            if state.get("champion") != bundle_id:
                return False
            at = _now()
            bake.update(status="passed", closed_at=at, evidence=evidence)
            state["history"].append(
                {"at": at, "bundle_id": bundle_id, "stage": "bake_passed", "reason": "guard"}
            )
            self._commit(state)
            return True

    def history(self) -> list[dict[str, Any]]:
        h: list[dict[str, Any]] = self._state()["history"]
        return h
