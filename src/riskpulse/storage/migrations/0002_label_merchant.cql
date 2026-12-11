-- Labels carry the merchant the chargeback was filed against (ADR-0009).
-- Additive and idempotent: Cassandra 5.0 supports ALTER TABLE ... ADD IF NOT EXISTS.
ALTER TABLE labels_by_txn ADD IF NOT EXISTS merchant_id text;
