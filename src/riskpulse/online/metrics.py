"""Prometheus metrics for the online services (ADR-0008 naming)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

from riskpulse.observability.metrics import LATENCY_BUCKETS_S

_EVENT_TIME_BUCKETS_S = (0.0, 1, 5, 10, 30, 60, 300, 900, 3600, 6 * 3600, 86_400)

# ---------------------------------------------------------------- scorer (RED)
SCORER_EVENTS = Counter(
    "riskpulse_scorer_events_total",
    "Transactions handled by the scorer, by outcome",
    ["outcome"],  # scored | degraded | invalid
)
SCORER_DECISIONS = Counter("riskpulse_scorer_decisions_total", "Decisions produced", ["decision"])
SCORER_RULE_ESCALATIONS = Counter(
    "riskpulse_scorer_rule_escalations_total",
    "Transactions raised to REVIEW by an escalation rule alone (ADR-0018)",
    ["rule"],
)
SCORER_ERRORS = Counter(
    "riskpulse_scorer_errors_total", "Scorer errors by component", ["component"]
)
SCORER_BATCH = Histogram(
    "riskpulse_scorer_batch_seconds",
    "Wall time to process one micro-batch, poll return to offset commit",
    buckets=LATENCY_BUCKETS_S,
)
SCORER_STAGE = Histogram(
    "riskpulse_scorer_stage_seconds",
    "Wall time per micro-batch stage",
    ["stage"],  # decode | features | model | memo | drift | produce | commit
    buckets=LATENCY_BUCKETS_S,
)
SCORER_BATCH_SIZE = Histogram(
    "riskpulse_scorer_batch_size", "Transactions per micro-batch",
    buckets=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024),
)  # fmt: skip
SCORER_ENGINE = Gauge(
    "riskpulse_scorer_engine_info",
    "1 for the inference engine serving each model role (ADR-0019 §5)",
    ["role", "engine", "model_id"],  # role: champion | degraded; engine: native | python
)
SCORER_MODEL_RELOADS = Counter(
    "riskpulse_scorer_model_reloads_total",
    "Hot reloads after the registry pointer moved (ADR-0026); failed ones keep the old models",
    ["outcome"],  # ok | failed
)
SCORER_MODEL_RELOAD_SECONDS = Histogram(
    "riskpulse_scorer_model_reload_seconds", "Time to load and self-check the new models",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)  # fmt: skip
GUARD_ROWS = Gauge("riskpulse_guard_rows", "Paired rows seen in the current bake (ADR-0026)")
GUARD_RATIO = Gauge(
    "riskpulse_guard_flag_rate_ratio",
    "Baking champion's flag rate over the previous champion's, same rows", ["level"],
)  # fmt: skip
GUARD_OUTCOMES = Counter(
    "riskpulse_guard_outcomes_total", "Bakes closed by the guard",
    ["outcome"],  # passed | rolled_back | rollback_refused | superseded
)  # fmt: skip
SCORER_NATIVE_PARITY = Gauge(
    "riskpulse_scorer_native_parity_max_abs_diff",
    "Largest calibrated-probability difference, native vs Python, in the load-time self-check",
    ["role"],
)
SCORER_REPLAYS = Counter(
    "riskpulse_scorer_replays_total",
    "Redeliveries answered from the T1 de-dup store, by how the decision was produced: "
    "memo = the first decision re-emitted (ADR-0032), rescored = no memo was stored",
    ["decision_source"],
)
# ---------------------------------------------------------------- drift (ADR-0021)
DRIFT_PSI = Gauge(
    "riskpulse_drift_psi",
    "PSI of the champion's recent inputs (and score) against its frozen reference profile",
    ["feature"],  # a feature name, or "score"
)
DRIFT_FLAG_RATE = Gauge(
    "riskpulse_drift_flag_rate",
    "Share of the champion's recent transactions flagged at each level (review = review+)",
    ["level"],
)
DRIFT_FLAG_RATE_REFERENCE = Gauge(
    "riskpulse_drift_flag_rate_reference",
    "The same share on the champion's validation window, from its model card",
    ["level"],
)
DRIFT_WINDOW_ROWS = Gauge(
    "riskpulse_drift_window_rows", "Transactions in the drift window (0: no profile loaded)"
)
BREAKER_OPEN = Gauge(
    "riskpulse_scorer_redis_breaker_open", "1 while the Redis circuit breaker is open"
)
T2_READS = Counter(
    "riskpulse_t2_reads_total", "T2 snapshot reads by freshness", ["status"]
)  # exact | stale | overrun
T2_READ_STALENESS = Histogram(
    "riskpulse_t2_read_staleness_event_seconds",
    "Event-time distance between the snapshot a transaction needed and the newest published",
    buckets=_EVENT_TIME_BUCKETS_S,
)

# ---------------------------------------------------------------- T2 aggregator
T2_EVENTS = Counter("riskpulse_t2_events_total", "Events applied by the aggregator", ["kind"])
T2_LATE = Counter("riskpulse_t2_late_events_total", "Events older than the published watermark")
T2_WRITES = Counter("riskpulse_t2_entity_writes_total", "Entity versions written to Redis")
T2_WATERMARK = Gauge(
    "riskpulse_t2_watermark_event_seconds", "Newest published snapshot boundary (event time)"
)
T2_PUBLISH = Histogram(
    "riskpulse_t2_publish_seconds", "Wall time of one advance + Redis publish",
    buckets=LATENCY_BUCKETS_S,
)  # fmt: skip
T2_CHECKPOINT = Histogram(
    "riskpulse_t2_checkpoint_seconds", "Wall time to write one checkpoint",
    buckets=LATENCY_BUCKETS_S,
)  # fmt: skip

# ---------------------------------------------------------------- persistence writer
PERSIST_ROWS = Counter("riskpulse_persist_rows_total", "Rows upserted", ["table"])
PERSIST_BATCH = Histogram(
    "riskpulse_persist_batch_seconds", "Wall time per persisted batch", buckets=LATENCY_BUCKETS_S
)
PERSIST_RETRIES = Counter("riskpulse_persist_retries_total", "Batches retried after an error")
PERSIST_INVALID = Counter("riskpulse_persist_invalid_total", "Messages skipped as invalid")
