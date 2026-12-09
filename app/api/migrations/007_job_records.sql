-- Migration 007: job records outlive their content.
-- Before: RESULT_TTL_S deleted the whole job row, so finished jobs vanished (status, timestamps, error included).
-- Now the TTL only removes the content (result, file name, caller metadata, options) and keeps the record;
-- DELETE /v1/jobs and the dashboard mark the record deleted (content removed at once). Records are deleted only by
-- JOB_RECORD_RETENTION_DAYS (0 = never). All statements are additive and idempotent.

-- The sealed private part (file name, externalId, metadata, options) is removed with the result.
ALTER TABLE ocr_jobs ALTER COLUMN private DROP NOT NULL;

ALTER TABLE ocr_jobs ADD COLUMN IF NOT EXISTS result_purged_at timestamptz;  -- content removed by retention
ALTER TABLE ocr_jobs ADD COLUMN IF NOT EXISTS deleted_at timestamptz;        -- deleted by the client or an admin
ALTER TABLE ocr_jobs ADD COLUMN IF NOT EXISTS deleted_by text;               -- client / admin:<user>

-- Jobs whose content is still held: the TTL purge and the status counts (/health, /metrics) only look at these, so
-- they stay fast however many records are kept.
CREATE INDEX IF NOT EXISTS ocr_jobs_held ON ocr_jobs (status, finished_at)
    WHERE result_purged_at IS NULL AND deleted_at IS NULL;
-- A client's jobs over time (dashboard, future client listings)
CREATE INDEX IF NOT EXISTS ocr_jobs_owner_created ON ocr_jobs (owner, created_at);
