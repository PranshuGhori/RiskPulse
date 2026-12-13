"""Bake guard: automatic rollback after a promotion (ADR-0026 §4).

One process per registry. It consumes ``txn.scored`` in its own consumer group, keeps the
rows the baking champion scored (degraded and redelivered rows excluded), re-scores each
on the features the scorer recorded with the champion it replaced, and feeds both
decisions to a :class:`PairedCanary`. On a breach it rolls the registry back, conditional
on the champion still being the one it watched, and scorers follow the pointer within
their reload interval. After ``bake_rows`` rows within the band it closes the bake as passed.

The guard never opens a bake: the registry does, on promotion, and a rollback never does,
so a rollback is never itself rolled back.
"""

from __future__ import annotations

import signal
import time
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
import orjson
from confluent_kafka import Consumer, Message

from riskpulse.infra.topics import TXN_SCORED
from riskpulse.ml.native import EngineMode, select_engine
from riskpulse.ml.registry import Registry, RegistryError
from riskpulse.observability.logging import get_logger
from riskpulse.online import metrics as m
from riskpulse.retraining.anchored import AnchoredCanary, AnchoredConfig, card_flag_rates
from riskpulse.retraining.canary import LEVELS, GuardrailConfig, PairedCanary, Verdict
from riskpulse.schemas.events import Decision

log = get_logger(__name__)

CODES = {Decision.APPROVE.value: 0, Decision.REVIEW.value: 1, Decision.DECLINE.value: 2}


class BakeGuard:
    def __init__(
        self,
        *,
        bootstrap: str,
        registry: Path,
        group: str = "riskpulse-guard",
        cfg: GuardrailConfig | None = None,
        engine: EngineMode = "auto",
        offset_reset: str = "earliest",
        poll_registry_s: float = 1.0,
        idle_exit_s: float | None = None,
        anchored: AnchoredConfig | None = None,
    ) -> None:
        self.registry = Registry(registry)
        self.cfg = cfg or GuardrailConfig()
        self.anchored = anchored  # guard v2 (ADR-0028 V4-5, proposed); None = ADR-0026 only
        self.engine = engine
        self.poll_registry_s, self.idle_exit_s = poll_registry_s, idle_exit_s
        self.consumer = Consumer(
            {
                "bootstrap.servers": bootstrap,
                "group.id": group,
                "enable.auto.commit": True,  # advisory: a replay after a crash only re-checks
                "auto.offset.reset": offset_reset,
                "enable.partition.eof": False,
            }
        )
        self.watching: str | None = None
        self.reference: Any = None
        self.canary: PairedCanary | None = None
        self.outcomes: list[dict[str, Any]] = []
        self._stop = False
        self._last_poll = 0.0

    def install_signal_handlers(self) -> None:
        def _h(signum: int, _f: FrameType | None) -> None:
            log.info("shutdown_requested", signal=signum)
            self._stop = True

        signal.signal(signal.SIGTERM, _h)
        signal.signal(signal.SIGINT, _h)

    # ------------------------------------------------------------------ registry
    def refresh(self) -> None:
        """Start watching a newly opened bake; stop if it closed or the champion moved."""
        bake = self.registry.bake()
        champion = self.registry.champion()
        baking = (
            bake is not None and bake.get("status") == "baking" and bake["bundle_id"] == champion
        )
        if not baking:
            if self.watching is not None:
                log.info("guard_stopped_watching", bundle=self.watching, champion=champion)
            self.watching, self.reference, self.canary = None, None, None
            return
        assert bake is not None  # noqa: S101 - narrowed by `baking`
        if self.watching == bake["bundle_id"]:
            return
        try:
            ref = self.registry.load(bake["against"]).single_threaded()
        except RegistryError as exc:  # e.g. the previous champion is from another spec
            log.error("guard_cannot_load_reference", against=bake["against"], error=str(exc))
            self.watching, self.reference, self.canary = None, None, None
            return
        self.reference, _ = select_engine(ref, self.engine)
        self.watching = bake["bundle_id"]
        self.canary = self._canary(bake["bundle_id"], bake["against"])
        log.info(
            "guard_watching", bundle=self.watching, against=bake["against"],
            anchored=isinstance(self.canary, AnchoredCanary),
        )  # fmt: skip

    def _canary(self, bundle: str, against: str) -> PairedCanary:
        if self.anchored is None:
            return PairedCanary(self.cfg)
        new = card_flag_rates(self.registry.get(bundle).card)
        ref = card_flag_rates(self.registry.get(against).card)
        if new is None or ref is None:
            # Never silently weaker: say that only the paired band is guarding this bake.
            log.warning("guard_anchor_unavailable", bundle=bundle, against=against)
            return PairedCanary(self.cfg)
        return AnchoredCanary({"new": new, "ref": ref}, self.cfg, self.anchored)

    # ------------------------------------------------------------------ rows
    def process(self, msgs: list[Message]) -> Verdict | None:
        if self.canary is None or self.watching is None:
            return None
        X, codes, scores = [], [], []
        for msg in msgs:
            if msg.error():
                continue
            body = orjson.loads(msg.value() or b"{}")
            if body.get("model_version") != self.watching or body.get("degraded"):
                continue
            if body.get("replayed"):  # its first delivery was already counted (ADR-0032)
                continue
            X.append(body["features"])
            codes.append(CODES[body["decision"]])
            scores.append(body["score"])
        if not X:
            return None
        x = np.asarray(X, dtype=np.float32)
        ref = self.reference
        verdict = self.canary.add(
            np.asarray(codes), ref.decide(ref.predict_proba(x), x), np.asarray(scores)
        )
        m.GUARD_ROWS.set(verdict.rows)
        for lv in LEVELS:
            m.GUARD_RATIO.labels(lv).set(self.canary.ratio(lv))
            if isinstance(self.canary, AnchoredCanary):
                m.GUARD_RATIO.labels(f"{lv}_anchored").set(self.canary.anchored(lv)[0])
        if verdict.status == "breach":
            self._rollback(verdict)
        elif verdict.status == "passed":
            closed = self.registry.close_bake(self.watching, evidence=verdict.to_dict())
            m.GUARD_OUTCOMES.labels("passed" if closed else "superseded").inc()
            self._record("passed" if closed else "superseded", verdict)
            self.watching, self.canary = None, None
        return verdict

    def _rollback(self, verdict: Verdict) -> None:
        bundle = self.watching
        try:
            restored = self.registry.rollback(
                reason=f"bake guard: {verdict.reason}",
                expected_champion=bundle,
                check_expected=True,
            )
        except RegistryError as exc:  # conflict, or nothing compatible to restore
            m.GUARD_OUTCOMES.labels("rollback_refused").inc()
            log.error("guard_rollback_refused", bundle=bundle, error=str(exc))
            self._record("rollback_refused", verdict, error=str(exc))
        else:
            m.GUARD_OUTCOMES.labels("rolled_back").inc()
            log.warning("guard_rolled_back", bundle=bundle, restored=restored, **verdict.to_dict())
            self._record("rolled_back", verdict, restored=restored)
        self.watching, self.canary = None, None

    def _record(self, outcome: str, verdict: Verdict, **extra: Any) -> None:
        self.outcomes.append(
            {"bundle": self.watching, "outcome": outcome, **verdict.to_dict(), **extra}
        )

    # ------------------------------------------------------------------ loop
    def run(self, *, max_outcomes: int | None = None) -> list[dict[str, Any]]:
        self.consumer.subscribe([TXN_SCORED.name])
        last_data = time.monotonic()
        log.info("guard_started", registry=str(self.registry.root), **self.cfg.to_dict())
        while not self._stop:
            now = time.monotonic()
            if now - self._last_poll >= self.poll_registry_s:
                self._last_poll = now
                self.refresh()
            msgs = self.consumer.consume(500, 0.2)
            if msgs:
                last_data = time.monotonic()
                self.process(msgs)
            elif self.idle_exit_s and time.monotonic() - last_data > self.idle_exit_s:
                break
            if max_outcomes is not None and len(self.outcomes) >= max_outcomes:
                break
        self.consumer.close()
        return self.outcomes
