-- Migration 008: per-client rate limits, quotas and synchronous slots shared by all replicas (app/api/limits.py),
-- and an index for fair job claiming across clients. Adds tables and an index only.
CREATE TABLE IF NOT EXISTS ocr_rate_counters (
    owner        text        NOT NULL,
    bucket       text        NOT NULL,  -- minute | day | month
    window_start timestamptz NOT NULL,
    count        integer     NOT NULL DEFAULT 0,
    PRIMARY KEY (owner, bucket, window_start)
);
CREATE TABLE IF NOT EXISTS ocr_sync_slots (
    owner      text        NOT NULL,
    slot       integer     NOT NULL,
    holder     text        NOT NULL,
    expires_at timestamptz NOT NULL,
    PRIMARY KEY (owner, slot)
);
CREATE INDEX IF NOT EXISTS ocr_sync_slots_holder ON ocr_sync_slots (holder);
CREATE INDEX IF NOT EXISTS ocr_jobs_processing_owner ON ocr_jobs (owner) WHERE status = 'processing';
