"""Streaming scoring worker (ARCHITECTURE §2, §10; ADR-0017).

Loop: consume a micro-batch from ``txn.raw`` → validate (invalid → ``txn.dlq``) → one Redis
round trip for T1 + T2 → one model call for the whole batch → decide → produce to
``txn.scored`` → wait for the broker's acknowledgements → commit offsets.

Delivery is at-least-once with idempotent effects:

* offsets are committed only after every output of the batch is acknowledged, so a crash
  re-delivers the batch;
* re-delivered transactions hit the T1 de-dup store, which returns the snapshot stored at
  first delivery: velocity state is never double counted;
* before a batch's records are produced, each fresh decision is stored as a memo next to
  its de-dup key (ADR-0032). A redelivery re-emits the memo: the same score, decision,
  model version and feature vector as the first record, flagged ``replayed=true``;
* ``txn.scored`` is keyed by ``txn_id``. The first record per ``txn_id`` is the decision of
  record, and Cassandra keeps every record in log order (``score_log_by_txn``).

If Redis fails, a circuit breaker opens and the batch is scored by the **degraded model**
(T0 features only, chosen by ADR-0015), flagged ``degraded=true``. Scoring never waits on
Redis recovering.
"""

from __future__ import annotations

import signal
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
import orjson
import redis
from confluent_kafka import Consumer, KafkaError, Message, Producer, TopicPartition
from numpy.typing import NDArray
from pydantic import ValidationError
from threadpoolctl import threadpool_limits

from riskpulse.features.engine import TxnIn, t0_features
from riskpulse.features.spec import DEFAULTS, FEATURE_SPEC_VERSION, N_FEATURES
from riskpulse.infra.topics import TXN_DLQ, TXN_RAW, TXN_SCORED
from riskpulse.ml.decision import APPROVE, DECLINE, REVIEW
from riskpulse.ml.native import EngineMode, NativeScorer, select_engine
from riskpulse.ml.registry import Registry
from riskpulse.ml.scorer import Scorer
from riskpulse.monitoring.drift import DriftWindow, ReferenceProfile
from riskpulse.observability.logging import get_logger
from riskpulse.online import metrics as m
from riskpulse.online.events import decode_txn
from riskpulse.online.kafka_util import commit_sync
from riskpulse.online.memo import T2_SLICE, Memo
from riskpulse.online.store import OnlineFeatures, OnlineFeatureStore
from riskpulse.schemas.events import Decision, utc_iso

log = get_logger(__name__)

SENT_AT = "sent_at_us"
_T0_DEFAULT_TAIL = DEFAULTS[8:]


class CircuitBreaker:
    """Closed → open on failure → half-open after ``cooldown_s`` (one trial batch)."""

    def __init__(self, cooldown_s: float = 5.0, clock: Callable[[], float] = time.monotonic):
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.opened_at: float | None = None

    def allow(self) -> bool:
        return self.opened_at is None or self.clock() - self.opened_at >= self.cooldown_s

    def success(self) -> None:
        if self.opened_at is not None:
            log.info("redis_breaker_closed")
        self.opened_at = None
        m.BREAKER_OPEN.set(0)

    def failure(self) -> None:
        if self.opened_at is None:
            log.warning("redis_breaker_opened", cooldown_s=self.cooldown_s)
        self.opened_at = self.clock()
        m.BREAKER_OPEN.set(1)


ServingScorer = Scorer | NativeScorer


@dataclass
class Models:
    champion: ServingScorer
    champion_id: str
    degraded: ServingScorer
    degraded_id: str
    engines: dict[str, dict[str, Any]] = field(default_factory=dict)  # role -> selection report
    profile: ReferenceProfile | None = None  # the champion's drift reference (ADR-0021)

    @classmethod
    def from_registry(cls, root: Path, engine: EngineMode = "auto") -> Models:
        """Load champion and degraded bundles, each on the engine ADR-0019 §5 selects."""
        reg = Registry(root)
        cid, did = reg.champion(), reg.degraded()
        if cid is None or did is None:
            raise RuntimeError(
                f"registry {root} needs a champion and a degraded model (run `make baselines`)"
            )
        loaded: dict[str, Any] = {}
        reports: dict[str, dict[str, Any]] = {}
        ids = {"champion": cid, "degraded": did}
        for role, bid in ids.items():
            loaded[role], reports[role] = select_engine(reg.load(bid).single_threaded(), engine)
        m.SCORER_ENGINE.clear()  # only after both loaded: a failed reload keeps the old series
        for role, report in reports.items():
            m.SCORER_ENGINE.labels(role, report["engine"], ids[role]).set(1)
            check = report.get("self_check")
            if check is not None:
                m.SCORER_NATIVE_PARITY.labels(role).set(check["prob_max_abs_diff"])
            log.info(
                "model_loaded", role=role, model_id=ids[role], engine=report["engine"],
                reason=report.get("reason"),
            )  # fmt: skip
        return cls(
            loaded["champion"], cid, loaded["degraded"], did, reports, _profile(reg.get(cid).card)
        )


def _profile(card: dict[str, Any]) -> ReferenceProfile | None:
    """The champion's reference profile; bundles trained before Phase 6 have none."""
    raw = card.get("reference_profile")
    if raw is None:
        log.warning("drift_profile_missing", reason="bundle predates ADR-0021")
        return None
    profile = ReferenceProfile.from_dict(raw)
    if profile.feature_spec_version != FEATURE_SPEC_VERSION:
        log.warning("drift_profile_spec_mismatch", profile=profile.feature_spec_version)
        return None
    return profile


class DriftMonitor:
    """Feeds the champion's scored rows to a sliding :class:`DriftWindow`; exports gauges.

    Off the latency path (ADR-0021 §3): :meth:`observe` only keeps a reference to the
    batch's arrays. The worker calls :meth:`flush` after the batch's outputs are acknowledged
    and its offsets committed. The window is updated once at least ``flush_rows`` rows or
    ``flush_every_s`` seconds have accumulated, which amortises its fixed per-call cost over
    many micro-batches. PSI is recomputed at most every ``export_every_s``.

    Degraded-mode rows are excluded: their T1/T2 columns are defaults, not inputs, so they
    would read as drift.
    """

    def __init__(
        self,
        profile: ReferenceProfile,
        window: int = 50_000,
        *,
        export_every_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        flush_rows: int = 256,
        flush_every_s: float = 1.0,
    ) -> None:
        self.window = DriftWindow(profile, window)
        self.export_every_s, self.clock = export_every_s, clock
        self.flush_rows, self.flush_every_s = flush_rows, flush_every_s
        self._pending: list[tuple[NDArray[Any], NDArray[Any], NDArray[Any]]] = []
        self._pending_rows = 0
        self._last_export = self._last_flush = -float("inf")
        for level, rate in profile.flag_rates.items():
            m.DRIFT_FLAG_RATE_REFERENCE.labels(level).set(rate)

    def observe(self, X: NDArray[Any], p: NDArray[Any], codes: NDArray[Any]) -> None:
        """O(1): the arrays are fresh per batch and never mutated after scoring."""
        self._pending.append((X, p, codes))
        self._pending_rows += len(X)

    def flush(self, force: bool = False) -> bool:
        """Apply the pending rows if enough have accumulated (or ``force``); True if applied."""
        now = self.clock()
        due = self._pending_rows >= self.flush_rows or now - self._last_flush >= self.flush_every_s
        if not self._pending or not (due or force):
            return False
        X = np.concatenate([b[0] for b in self._pending])
        p = np.concatenate([b[1] for b in self._pending])
        codes = np.concatenate([b[2] for b in self._pending])
        self._pending, self._pending_rows, self._last_flush = [], 0, now
        self.window.add(X, p, codes >= REVIEW, codes >= DECLINE)
        if now - self._last_export >= self.export_every_s:
            self._last_export = now
            self.export()
        return True

    def export(self) -> None:
        for name, value in self.window.psi().items():
            m.DRIFT_PSI.labels(name).set(value)
        for level, rate in self.window.flag_rates().items():
            m.DRIFT_FLAG_RATE.labels(level).set(rate)
        m.DRIFT_WINDOW_ROWS.set(self.window.filled)


DECISIONS: dict[int, Decision] = {
    APPROVE: Decision.APPROVE,
    REVIEW: Decision.REVIEW,
    DECLINE: Decision.DECLINE,
}


@dataclass
class ScoredBatch:
    payloads: list[tuple[str, bytes]] = field(default_factory=list)  # (txn_id, json)
    degraded: bool = False


class ScoringCore:
    """Everything between decoded transactions and output payloads; no Kafka."""

    def __init__(
        self,
        store: OnlineFeatureStore | None,
        models: Models,
        breaker: CircuitBreaker,
        drift: DriftMonitor | None = None,
    ) -> None:
        self.store = store
        self.models = models
        self.breaker = breaker
        self.drift = drift

    def features(self, txns: list[TxnIn]) -> list[OnlineFeatures] | None:
        if self.store is None or not self.breaker.allow():
            return None
        try:
            out = self.store.compute(txns)
        except redis.RedisError as exc:
            m.SCORER_ERRORS.labels("redis").inc()
            log.warning("redis_error", error=type(exc).__name__, detail=str(exc)[:200])
            self.breaker.failure()
            return None
        self.breaker.success()
        return out

    def score(self, txns: list[TxnIn], events: list[Any], started: float) -> ScoredBatch:
        t = time.perf_counter()
        online = self.features(txns)
        m.SCORER_STAGE.labels("features").observe(time.perf_counter() - t)

        t = time.perf_counter()
        degraded = online is None
        memos: list[Memo | None] = [None] * len(txns)
        if online is None:
            X = np.array([(*t0_features(x), *_T0_DEFAULT_TAIL) for x in txns], np.float32)
            scorer, model_id = self.models.degraded, self.models.degraded_id
        else:
            X = np.array([o.features for o in online], np.float32)
            scorer, model_id = self.models.champion, self.models.champion_id
            memos = [o.memo for o in online]
            for i, memo in enumerate(memos):
                if memo is not None:  # the first delivery's T2 values (ADR-0032)
                    X[i, T2_SLICE] = memo.t2
        p = scorer.predict_proba(X)
        # Escalation rules need T1 features, so they are not applied in degraded mode.
        codes = scorer.decide(p, None if degraded else X)
        fresh = np.array([memo is None for memo in memos], dtype=bool)
        for i, memo in enumerate(memos):
            if memo is not None:  # re-emit the decision of record, whatever the model now says
                p[i], codes[i] = memo.score, memo.code
        if not degraded and scorer.policy is not None:
            below = (p <= scorer.policy.review_threshold) & fresh
            for rule in scorer.policy.rules:
                n = int((rule.hits(X) & below).sum())
                if n:
                    m.SCORER_RULE_ESCALATIONS.labels(rule.name).inc(n)
        m.SCORER_STAGE.labels("model").observe(time.perf_counter() - t)
        if self.drift is not None and not degraded and fresh.any():
            self.drift.observe(X[fresh], p[fresh], codes[fresh])  # applied after the commit

        out = self._payloads(
            txns, events, online=online, memos=memos, X=X, p=p, codes=codes,
            model_id=model_id, started=started,
        )  # fmt: skip
        m.SCORER_EVENTS.labels("degraded" if degraded else "scored").inc(len(txns))
        return out

    def _payloads(
        self,
        txns: list[TxnIn],
        events: list[Any],
        *,
        online: list[OnlineFeatures] | None,
        memos: list[Memo | None],
        X: NDArray[Any],
        p: NDArray[Any],
        codes: NDArray[Any],
        model_id: str,
        started: float,
    ) -> ScoredBatch:
        """Build the records; store fresh decisions' memos before returning them."""
        scored_at = utc_iso(datetime.now(UTC))
        latency_us = int((time.perf_counter() - started) * 1e6)
        out = ScoredBatch(degraded=online is None)
        new_memos: list[tuple[TxnIn, Memo]] = []
        for i, (x, ev) in enumerate(zip(txns, events, strict=True)):
            d = DECISIONS[int(codes[i])]
            m.SCORER_DECISIONS.labels(d.value).inc()
            o = online[i] if online is not None else None
            memo = memos[i]
            if o is not None:
                status = "exact" if o.t2.exact else ("overrun" if o.t2.overrun else "stale")
                m.T2_READS.labels(status).inc()
                if o.t2.stale_ms:
                    m.T2_READ_STALENESS.observe(o.t2.stale_ms / 1000.0)
                if o.duplicate:
                    m.SCORER_REPLAYS.labels("memo" if memo is not None else "rescored").inc()
                if memo is None:  # a fresh decision: remember it before it is produced
                    memo = Memo(
                        float(p[i]), int(codes[i]), latency_us, o.t2.stale_ms,
                        tuple(float(v) for v in X[i, T2_SLICE]), scored_at, model_id,
                    )  # fmt: skip
                    new_memos.append((x, memo))
            body = {
                "schema_version": 1,
                "event_type": "scored",
                "txn_id": x.txn_id,
                "card_id": x.card,
                "event_ts": utc_iso(ev.event_ts),
                "scored_at": memo.scored_at if memo is not None else scored_at,
                "score": memo.score if memo is not None else float(p[i]),
                "decision": d.value,
                "model_version": memo.model_version if memo is not None else model_id,
                "feature_spec_version": FEATURE_SPEC_VERSION,
                "features": X[i].tolist(),
                "degraded": o is None,
                "latency_us": memo.latency_us if memo is not None else latency_us,
                "t2_stale_ms": memo.t2_stale_ms if memo is not None else None,
                "replayed": bool(o.duplicate) if o is not None else False,
            }
            out.payloads.append((x.txn_id, orjson.dumps(body)))
        self._remember(new_memos)
        return out

    def _remember(self, new: list[tuple[TxnIn, Memo]]) -> None:
        """Store fresh decisions before their records are produced (ADR-0032).

        A failure is not fatal: the records are still emitted and stay the first on the log,
        but a later redelivery of these transactions is re-scored instead of re-emitted.
        """
        if not new or self.store is None:
            return
        t = time.perf_counter()
        try:
            self.store.remember([x for x, _ in new], [memo for _, memo in new])
        except redis.RedisError as exc:
            m.SCORER_ERRORS.labels("redis_memo").inc()
            log.warning("decision_memo_failed", error=type(exc).__name__, rows=len(new))
            self.breaker.failure()
        m.SCORER_STAGE.labels("memo").observe(time.perf_counter() - t)


def consumer_config(bootstrap: str, group: str, offset_reset: str) -> dict[str, Any]:
    return {
        "bootstrap.servers": bootstrap,
        "group.id": group,
        "enable.auto.commit": False,
        "auto.offset.reset": offset_reset,
        "partition.assignment.strategy": "cooperative-sticky",
        "fetch.wait.max.ms": 5,  # latency over batching efficiency
        "session.timeout.ms": 10_000,
        "enable.partition.eof": False,
    }


def producer_config(bootstrap: str, client_id: str) -> dict[str, Any]:
    return {
        "bootstrap.servers": bootstrap,
        "client.id": client_id,
        "enable.idempotence": True,
        "acks": "all",
        "compression.type": "lz4",
        "linger.ms": 1,
    }


class ScoringWorker:
    def __init__(
        self,
        *,
        bootstrap: str,
        redis_url: str,
        registry: Path,
        group: str = "riskpulse-scorer",
        namespace: str = FEATURE_SPEC_VERSION,
        batch_max: int = 500,
        poll_timeout_s: float = 0.005,
        offset_reset: str = "earliest",
        redis_timeout_s: float = 0.25,
        breaker_cooldown_s: float = 5.0,
        max_events: int | None = None,
        idle_exit_s: float | None = None,
        engine: EngineMode = "auto",
        drift_window: int = 50_000,
        reload_every_s: float = 2.0,
        dedupe_window_s: float = 86_400.0,
    ) -> None:
        if not namespace.startswith(FEATURE_SPEC_VERSION):
            raise ValueError(f"namespace {namespace!r} must start with {FEATURE_SPEC_VERSION}")
        self.models = Models.from_registry(registry, engine)
        client = redis.Redis.from_url(
            redis_url, socket_timeout=redis_timeout_s, socket_connect_timeout=redis_timeout_s
        )
        try:
            store: OnlineFeatureStore | None = OnlineFeatureStore(
                client, spec=namespace, seen_ttl_ms=round(dedupe_window_s * 1000)
            )
        except redis.RedisError as exc:  # start degraded rather than not at all
            log.warning("redis_unavailable_at_start", error=str(exc)[:200])
            store = None
        self.breaker = CircuitBreaker(breaker_cooldown_s)
        self.registry, self.engine, self.drift_window = registry, engine, drift_window
        self.reload_every_s = reload_every_s
        self._pointer = (self.models.champion_id, self.models.degraded_id)
        self._failed_pointer: tuple[str | None, str | None] | None = None
        self._last_check = time.monotonic()
        self.core = ScoringCore(store, self.models, self.breaker, self._drift_for(self.models))
        self.client, self.namespace, self._redis_url = client, namespace, redis_url
        self.consumer = Consumer(consumer_config(bootstrap, group, offset_reset))
        self.producer = Producer(producer_config(bootstrap, f"{group}-producer"))
        self.batch_max, self.poll_timeout_s = batch_max, poll_timeout_s
        self.max_events, self.idle_exit_s = max_events, idle_exit_s
        self.handled = 0
        self._stop = False
        self._delivery_errors: list[str] = []

    def _drift_for(self, models: Models) -> DriftMonitor | None:
        p = models.profile
        return DriftMonitor(p, self.drift_window) if p and self.drift_window > 0 else None

    def maybe_reload(self, *, force: bool = False) -> bool:
        """Follow the registry pointer (ADR-0026). Between batches, never inside one.

        The new champion and degraded model are loaded and self-checked before the swap, so
        a batch is scored entirely by one pair. A pointer that fails to load is logged and
        counted, the old models keep serving, and it is not retried until the pointer moves
        again. Returns True if the models changed.
        """
        now = time.monotonic()
        if not force and (self.reload_every_s <= 0 or now - self._last_check < self.reload_every_s):
            return False
        self._last_check = now
        reg = Registry(self.registry)
        pointer = (reg.champion(), reg.degraded())
        if pointer in (self._pointer, self._failed_pointer):
            return False
        t = time.perf_counter()
        try:
            models = Models.from_registry(self.registry, self.engine)
        except Exception as exc:  # noqa: BLE001 - any load failure must keep serving
            m.SCORER_MODEL_RELOADS.labels("failed").inc()
            log.error(
                "model_reload_failed", champion=pointer[0], degraded=pointer[1],
                error=f"{type(exc).__name__}: {str(exc)[:300]}",
                serving=self._pointer[0],
            )  # fmt: skip
            self._failed_pointer = pointer
            return False
        self.models = self.core.models = models
        self.core.drift = self._drift_for(models)
        previous, self._pointer = self._pointer, (models.champion_id, models.degraded_id)
        self._failed_pointer = None
        elapsed = time.perf_counter() - t
        m.SCORER_MODEL_RELOADS.labels("ok").inc()
        m.SCORER_MODEL_RELOAD_SECONDS.observe(elapsed)
        log.info(
            "models_reloaded", champion=models.champion_id, degraded=models.degraded_id,
            previous_champion=previous[0], seconds=round(elapsed, 3),
        )  # fmt: skip
        return True

    # ------------------------------------------------------------------ lifecycle
    def install_signal_handlers(self) -> None:
        def _h(signum: int, _f: FrameType | None) -> None:
            log.info("shutdown_requested", signal=signum)
            self._stop = True

        signal.signal(signal.SIGTERM, _h)
        signal.signal(signal.SIGINT, _h)

    def _on_delivery(self, err: KafkaError | None, _msg: Message) -> None:
        if err is not None:
            self._delivery_errors.append(str(err))

    def run(self) -> int:
        self.consumer.subscribe([TXN_RAW.name])
        log.info(
            "scorer_started", champion=self.models.champion_id,
            degraded=self.models.degraded_id, namespace=self.namespace,
        )  # fmt: skip
        last_data = time.monotonic()
        with threadpool_limits(1):
            while not self._stop:
                self.maybe_reload()
                msgs = self.consumer.consume(self.batch_max, self.poll_timeout_s)
                if not msgs:
                    if self.idle_exit_s and time.monotonic() - last_data > self.idle_exit_s:
                        break
                    continue
                last_data = time.monotonic()
                self.process(msgs)
                if self.max_events is not None and self.handled >= self.max_events:
                    break
        self.close()
        return self.handled

    def close(self) -> None:
        self.producer.flush(10)
        self.consumer.close()  # leaves the group promptly; offsets are already committed
        log.info("scorer_stopped", handled=self.handled)

    # ------------------------------------------------------------------ one batch
    def process(self, msgs: list[Message]) -> None:
        started = time.perf_counter()
        t = started
        txns, events, sources = [], [], []
        for msg in msgs:
            if msg.error():
                m.SCORER_ERRORS.labels("kafka").inc()
                log.warning("consume_error", error=str(msg.error()))
                continue
            try:
                x, ev = decode_txn(msg.value() or b"")
            except ValidationError as exc:
                self._dead_letter(msg, exc)
                continue
            txns.append(x)
            events.append(ev)
            sources.append(msg)
        m.SCORER_STAGE.labels("decode").observe(time.perf_counter() - t)

        if txns:
            m.SCORER_BATCH_SIZE.observe(len(txns))
            batch = self.core.score(txns, events, started)
            t = time.perf_counter()
            for (txn_id, body), src in zip(batch.payloads, sources, strict=True):
                headers = [h for h in (src.headers() or []) if h[0] == SENT_AT]
                self._produce(TXN_SCORED.name, txn_id.encode(), body, headers)
            m.SCORER_STAGE.labels("produce").observe(time.perf_counter() - t)

        t = time.perf_counter()
        self._commit(msgs)
        m.SCORER_STAGE.labels("commit").observe(time.perf_counter() - t)
        self.handled += len(msgs)
        m.SCORER_BATCH.observe(time.perf_counter() - started)
        drift = self.core.drift
        if drift is not None:  # after the outputs are acknowledged: off the latency path
            t = time.perf_counter()
            if drift.flush():
                m.SCORER_STAGE.labels("drift").observe(time.perf_counter() - t)

    def _produce(self, topic: str, key: bytes, value: bytes, headers: list[Any]) -> None:
        while True:
            try:
                self.producer.produce(
                    topic, value=value, key=key, headers=headers, on_delivery=self._on_delivery
                )
                return
            except BufferError:
                self.producer.poll(0.01)

    def _dead_letter(self, msg: Message, exc: Exception) -> None:
        m.SCORER_EVENTS.labels("invalid").inc()
        err = str(exc).splitlines()[0][:500]
        self._produce(
            TXN_DLQ.name, msg.key() or b"", msg.value() or b"",
            [("error", err.encode()), ("source_topic", (msg.topic() or "").encode()),
             ("source_offset", str(msg.offset()).encode())],
        )  # fmt: skip

    @staticmethod
    def _on_commit_retry(err: KafkaError) -> None:
        m.SCORER_ERRORS.labels("commit_retry").inc()
        log.warning("commit_retry", error=err.name())

    def _commit(self, msgs: list[Message]) -> None:
        """Wait for every output's acknowledgement, then commit the batch's offsets."""
        remaining = self.producer.flush(30)
        if remaining or self._delivery_errors:
            errs, self._delivery_errors = self._delivery_errors, []
            m.SCORER_ERRORS.labels("produce").inc()
            # Do not commit: the batch will be re-delivered and de-duplicated.
            raise RuntimeError(f"{remaining} undelivered outputs; errors: {errs[:3]}")
        offsets: dict[tuple[str, int], int] = {}
        for msg in msgs:
            if msg.error() is None:
                key = (msg.topic() or "", msg.partition() or 0)
                offsets[key] = max(offsets.get(key, -1), (msg.offset() or 0) + 1)
        if offsets:
            commit_sync(
                self.consumer,
                [TopicPartition(tp, p, o) for (tp, p), o in offsets.items()],
                on_retry=self._on_commit_retry,
            )


if len(DEFAULTS) != N_FEATURES:  # pragma: no cover
    raise ImportError("spec layout mismatch")
