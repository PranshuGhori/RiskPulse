-- RiskPulse initial schema. Tables are modelled around queries (ARCHITECTURE §7).
-- Applied in order by riskpulse.storage.migrations. Never edit an applied migration:
-- the runner verifies checksums and refuses to continue when one has changed.

-- Analyst/API lookup: a card's recent history, newest first. Partitions cover one month
-- each, so they stay bounded.
CREATE TABLE IF NOT EXISTS transactions_by_card (
    card_id          text,
    month            text,
    event_ts         timestamp,
    txn_id           uuid,
    customer_id      text,
    merchant_id      text,
    mcc              int,
    amount_cents     bigint,
    currency         text,
    channel          text,
    lat              double,
    lon              double,
    issuer_country   text,
    merchant_country text,
    device_id        text,
    ip_address       text,
    PRIMARY KEY ((card_id, month), event_ts, txn_id)
) WITH CLUSTERING ORDER BY (event_ts DESC, txn_id ASC)
  AND compaction = {'class': 'TimeWindowCompactionStrategy',
                    'compaction_window_unit': 'DAYS', 'compaction_window_size': 1};

-- Training extracts: time-bounded scans. Each day is spread over 16 buckets
-- (hash(txn_id) % 16) so no single partition is hot.
CREATE TABLE IF NOT EXISTS transactions_by_day (
    day       date,
    bucket    smallint,
    event_ts  timestamp,
    txn_id    uuid,
    payload   blob,
    PRIMARY KEY ((day, bucket), event_ts, txn_id)
) WITH compaction = {'class': 'TimeWindowCompactionStrategy',
                     'compaction_window_unit': 'DAYS', 'compaction_window_size': 1};

-- Score audit trail, including the exact feature vector used (feature logging).
CREATE TABLE IF NOT EXISTS scores_by_txn (
    txn_id               uuid PRIMARY KEY,
    card_id              text,
    event_ts             timestamp,
    scored_at            timestamp,
    score                float,
    decision             text,
    model_version        text,
    feature_spec_version text,
    features             list<float>,
    degraded             boolean,
    latency_us           int
);

-- Delayed labels (chargebacks). Upserts by txn_id make replays idempotent.
CREATE TABLE IF NOT EXISTS labels_by_txn (
    txn_id    uuid PRIMARY KEY,
    card_id   text,
    is_fraud  boolean,
    source    text,
    label_ts  timestamp
);
