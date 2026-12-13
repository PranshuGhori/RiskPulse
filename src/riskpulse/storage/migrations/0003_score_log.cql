-- Score audit log (ADR-0032): every record on txn.scored, never overwritten.
--
-- The clustering key is the record's position on the log. A redelivered record
-- (replayed = true) gets its own row after the first one, and persisting the same Kafka
-- record again rewrites identical values, so redelivery to the writer stays idempotent.
-- txn.scored is keyed by txn_id, so every record of a transaction is on one partition and
-- offset order is log order. The decision of record is the first row:
--   SELECT ... FROM score_log_by_txn WHERE txn_id = ? LIMIT 1
--
-- Replaces scores_by_txn, which upserted by txn_id and so kept the *last* record. That
-- table is no longer written; its existing rows are kept.
CREATE TABLE IF NOT EXISTS score_log_by_txn (
    txn_id               uuid,
    log_partition        int,
    log_offset           bigint,
    card_id              text,
    event_ts             timestamp,
    scored_at            timestamp,
    score                double,
    decision             text,
    model_version        text,
    feature_spec_version text,
    features             list<float>,
    degraded             boolean,
    latency_us           int,
    t2_stale_ms          bigint,
    replayed             boolean,
    PRIMARY KEY (txn_id, log_partition, log_offset)
) WITH CLUSTERING ORDER BY (log_partition ASC, log_offset ASC);
