-- Migration 009: one row per /v1 request, success or error (app/api/requestlog.py). No document content: route
-- templates (not raw paths), sizes, status, timings and token counts only. Kept REQUEST_LOG_RETENTION_DAYS.
-- A plain table with time indexes; monthly partitioning can come later if the volume needs it.
CREATE TABLE IF NOT EXISTS ocr_request_log (
    id          bigserial   PRIMARY KEY,
    at          timestamptz NOT NULL DEFAULT now(),
    request_id  text,
    client_id   text,
    method      text        NOT NULL,
    route       text        NOT NULL,
    permission  text,
    kind        text,           -- async | sync | status
    status      integer     NOT NULL,
    error_code  text,
    duration_ms integer     NOT NULL,
    bytes_in    bigint,
    bytes_out   bigint,
    job_id      text,
    tokens_in   integer,
    tokens_out  integer,
    llm_calls   integer,
    instance    text
);
CREATE INDEX IF NOT EXISTS ocr_request_log_at ON ocr_request_log (at);
CREATE INDEX IF NOT EXISTS ocr_request_log_client_at ON ocr_request_log (client_id, at);
CREATE INDEX IF NOT EXISTS ocr_request_log_route_at ON ocr_request_log (route, at);
CREATE INDEX IF NOT EXISTS ocr_request_log_request_id ON ocr_request_log (request_id);
