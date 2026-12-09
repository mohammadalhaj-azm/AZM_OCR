# Production Readiness Audit — 2026-12-08

Branch audited: `feat/new-api-arbitrator` (b3c8e16). Read-only audit: no code, config, data or database changed.
Tests were **not run** (no access to the AI models). Every claim below cites the file it comes from. Items marked
**UNVERIFIED** depend on things not in the repo (Kubernetes Secret `ocr-env`, cluster/DB backups, real traffic).

## Implementation status (updated 2026-12-08, uncommitted on this branch)

| Phase | Done in code | Not done / needs people |
|---|---|---|
| 0 | Encryption key rotation (`RESULT_ENCRYPTION_OLD_KEYS`, `python -m app.cli reseal`); public-ingress-v1-only manifest in `deploy/k8s/optional/` | Rotating the committed secrets, removing them from git history, applying the ingress, DB backups |
| 1 | Migration 007, content-only TTL purge, soft delete, per-client retention, `410 result_expired`, retention/storage views | Raising `RESULT_TTL_S` in production |
| 2 | `app/api/permissions.py`, `require_permission` on every `/v1` route (startup check), legacy-scope mapping, `DISABLED_APIS`, dashboard checkboxes | Moving the hosted deployment from `API_KEYS` to the registry |
| 3 | Migration 009 `ocr_request_log` with batched writer, LLM token usage (requests and `job.done`), dashboard "API requests" with p50/p95/p99 | Monthly partitioning; `job.stage` events |
| 4 | Migration 008: per-client rate/day/month limits and cross-replica sync slots in Postgres; fair claiming by owner | Handwriting endpoint has no per-client slot yet |
| 5 | Roles admin/operator/client-admin/config-admin/security-admin/viewer, per-route actions, session revocation, job cancel (client + dashboard) | Users stay in `ADMIN_USERS_FILE` (no DB users, no MFA/SSO); retry of failed jobs is not possible (the upload is gone) |
| 6 | `SERVICE_ROLE` api/worker, LLM circuit breaker, `JOB_MAX_RUNTIME_S`, optional worker/HPA/PDB/NetworkPolicy manifests | Applying the manifests; measuring CPU requests; audit-table partitioning |
| 7 | `.github/workflows/test.yml`: lint, tests with Postgres, OpenAPI check, pip-audit, Trivy (report-only) | Load tests on staging |

---

## 1. Executive summary

The codebase is **well-built for a single-tenant, moderate-load service** and much better than average on privacy:
encrypted-at-rest uploads/results (`app/api/sealer.py`), hashed API keys, transactional audit trail, Postgres
`SKIP LOCKED` queue with heartbeats and stale-job recovery, webhook outbox, versioned dashboard config applied live
to all replicas, admin CSRF/CSP/scrypt/throttling.

It is **not production-ready for a multi-client platform** yet. Blocking issues:

| # | Blocker | Severity |
|---|---|---|
| 1 | **Data "disappearing" is by design**: finished jobs (status + result) are hard-deleted `RESULT_TTL_S` after completion — **3600 s (1 h)** default and in `deploy/hosted.env`; 24 h for profile `civil-ids`. | Critical |
| 2 | **Production secrets committed to git**: `deploy/hosted.env` (API key, LLM keys, DB password, `RESULT_ENCRYPTION_KEY`, admin session secret) and the **admin password in plaintext** in `deploy/README.md:39`. Repo is private, but every collaborator/fork/CI log has them. | Critical |
| 3 | **Admin dashboard, `/metrics`, `/docs` are on the public ingress** (`deploy/k8s/base/ingress/app.yaml`, path `/`) with `ADMIN_COOKIE_SECURE=false` in hosted.env. | Critical |
| 4 | **API permissions are only 2 coarse scopes** (`documents`, `extract`) covering 6 endpoints; `GET/DELETE /v1/jobs` need no scope. No per-endpoint control, no global API on/off. | High |
| 5 | **No rate limits or quotas** (only queue-depth and concurrent-extract caps, per process). | High |
| 6 | **No database backups / HA** in the repo: one Postgres pod, one 20 Gi PVC. | High (UNVERIFIED at infra level) |
| 7 | **Sync request logging is partial**: success events only for extract/handwriting/arbitrator; no per-request log with latency for all calls; no token usage. | Medium |
| 8 | **Admin RBAC is 2 roles** (`admin`, `viewer`); every admin can do everything incl. key creation and deletion. | Medium |
| 9 | **No tests in CI** (`.github/workflows/build-push-image.yml` builds and pushes only). | Medium |

Verdict: **fix 1–3 before any client traffic; 4–6 before onboarding a second client.**

---

## 2. Architecture overview

```
Client ──HTTPS──▶ ALB Ingress ──▶ Service :8000 ──▶ Deployment azm-ocr-platform (2 replicas, uvicorn, 1 process each)
                                                      ├─ FastAPI routes (/v1, /health, /metrics, /docs, /admin)
                                                      ├─ Worker threads (claim jobs from Postgres)     app/api/worker.py
                                                      ├─ Webhook dispatcher threads (outbox)          app/api/webhook.py
                                                      ├─ Admin runtime: sampler, alerts, config poll   app/admin/
                                                      └─▶ PostgreSQL StatefulSet (1 pod, PVC 20 Gi)    deploy/k8s/base/statefulsets
Hosted models (internal network): text LLM, vision LLM, Nuqta (printed AR), PaddleOCR layout service (OCR_BACKEND=remote)
```

* **API + worker + dashboard run in the same process.** Scaling API pods also scales workers (coupled).
* **Store**: `JOB_STORE=memory|postgres` (`app/api/store.py`, `store_pg.py`). Migrations 001–006, auto-applied at start
  under an advisory lock.
* **Clients**: `API_KEYS` (each key = client with all scopes) **or** `CLIENTS_FILE` YAML **or** dashboard-managed
  registry in `ocr_config_versions` (`app/api/clients.py`, `app/admin/managed_config.py`). Hosted deployment uses
  `API_KEYS` → **dashboard client management is disabled there** (`managed_config.py` header: "Not available with
  API_KEYS").
* **Processing profiles** per client (`app/profiles.py`): text/MRZ return, LLM on/off, `max_pages`, `result_ttl_s`…
* **Pipelines**: `app/pipeline.py` (OCR + ID detection), `app/answer` (extract-and-answer), `app/printed` (Nuqta),
  `app/handwriting`, `app/arbitrator`.

---

## 3. Complete API inventory

### Client API (header `X-Api-Key`)

| Method | Path | Type | Current permission | File |
|---|---|---|---|---|
| POST | `/v1/documents` | Async (job) | scope `documents` | `app/api/routes/documents.py` |
| POST | `/v1/extract-and-answer` | Async (job), experimental | scope `documents` | `routes/answer.py` |
| POST | `/v1/printed/extract-and-answer` | Async (job), experimental | scope `documents` | `routes/printed.py` |
| GET | `/v1/jobs/{job_id}` (`?wait=` long-poll) | Status/result | **any valid key** (owner check) | `routes/jobs.py` |
| DELETE | `/v1/jobs/{job_id}` | Hard delete | **any valid key** (owner check) | `routes/jobs.py` |
| POST | `/v1/extract` | Sync | scope `extract` | `routes/extract.py` |
| POST | `/v1/handwriting` | Sync, experimental | scope `extract` | `routes/handwriting.py` |
| POST | `/v1/arbitrator/eligibility` | Sync, experimental | scope `extract` | `routes/arbitrator.py` |

There is no separate "document upload/status/result" or "job creation" API: a document **is** a job.

### Unauthenticated

`GET /health`, `/health/live`, `/health/ready`, `/health/handwriting`, `/health/printed`, `/metrics`
(when `METRICS_ENABLED`, default true), FastAPI defaults `/docs`, `/redoc`, `/openapi.json` (not disabled anywhere).

### Admin API (`/admin/api/*`, session cookie; writes need role `admin` + CSRF header) — `app/admin/routes.py`

Session: `POST login`, `POST logout`, `GET me`. Live: `GET live`, `GET stream` (SSE). `GET overview`.
Documents: `GET documents`, `GET documents/{id}`, `DELETE documents/{job_id}`. System: `GET system`,
`GET system/history`. `GET ai`. Integrations: `GET integrations`, `GET integrations/{client_id}`.
Logs/audit: `GET logs`, `GET audit` (JSON/CSV), `GET trace`. Config: `GET|PUT config/settings`,
`GET config/registry`, `PUT|DELETE config/clients/{id}`, `POST config/clients/{id}/keys`,
`DELETE config/clients/{id}/keys/{fingerprint}`, `POST config/clients/{id}/webhook-secret`,
`PUT|DELETE config/profiles/{name}`, `GET config/rules`, `POST config/rules/validate`, `PUT|DELETE config/rules/{name}`,
`GET config/history`, `GET config/versions/{id}`, `POST config/versions/{id}/restore`, `GET config/export/registry`.
Alerts: `GET alerts`, `POST alerts/{id}/ack`. Pages: `/admin`, `/admin/login`, `/admin/static/*`.

---

## 4. Data deletion & persistence investigation (requirement 5)

Every mechanism that deletes data:

| # | Mechanism | What it deletes | When | File | Verdict |
|---|---|---|---|---|---|
| D1 | **`Worker.sweep` → `purge_finished_before`** (every 30 s, every replica) | **Whole `ocr_jobs` row**: status, result, error, filename/metadata; cascades idempotency key | `finished_at + RESULT_TTL_S` (default **3600 s**; `hosted.env` 3600; profile `result_ttl_s`, e.g. 86400 for `civil-ids` in `config/clients.yaml`) | `worker.py:132-144`, `store_pg.py` `purge_finished_before` | **Root cause** of disappearing data. Must change. |
| D2 | `finish()` / `requeue_stale()` | Upload bytes (`ocr_job_uploads`) | When a job is done/failed | `store_pg.py` | Correct by privacy design; but it makes admin "retry failed job" impossible without re-upload. |
| D3 | `purge_events_before` | Audit events | `AUDIT_RETENTION_DAYS` = 365 | `worker.py:140` | Fine; make it admin-visible. |
| D4 | Admin `purge_logs_before` | Stored WARNING+ logs | `LOG_RETENTION_DAYS` = 30 | `app/admin/` | Fine. |
| D5 | Admin `purge_samples_before` | Resource samples | `SAMPLE_RETENTION_H` = 24 | `app/admin/` | Fine. |
| D6 | `DELETE /v1/jobs/{id}` | Job row (hard) | Client call | `routes/jobs.py` | Keep; add soft delete. |
| D7 | `DELETE /admin/api/documents/{id}` | Job row (hard) | Admin call (audited) | `admin/routes.py:302` | Keep; add soft delete + reason. |
| D8 | `DELETE /admin/api/config/clients/{id}` | Client from registry (versioned → restorable) | Admin call | `admin/routes.py:609` | Jobs become orphaned; prefer "disable". |
| D9 | `JOB_STORE=memory` | Everything on restart | Default in `.env.example` and `config.py` | `store.py` | Blocked in production by `check_production` (good). |
| D10 | In-RAM log buffer | Recent logs | Pod restart | `admin/logbuffer.py` | Expected. |
| D11 | `emptyDir {medium: Memory}` on `/tmp` | Memory-store uploads only | Pod restart | `k8s .../app.yaml` | Not used with Postgres. |
| D12 | Postgres PVC | — | Survives pod restarts; Argo `prune` doesn't delete StatefulSet PVCs | `statefulsets/postgres.yaml` | Safe, but **no backup**. `docker compose down -v` would wipe `postgres-data`. |
| D13 | Webhook pending | Keeps the job past TTL until delivered/given up | — | `purge_finished_before` | Fine. |

**Why the dashboard still "shows" the documents**: the documents list is built from the audit trail (kept 365 days),
joined to `ocr_jobs`; after D1 the status reads `deleted` (`admin/store.py`, `coalesce(j.status, 'deleted')`).

**UNVERIFIED**: the actual `RESULT_TTL_S` in Kubernetes Secret `ocr-env`, and any dashboard override saved in
`ocr_config_versions` (`result_ttl_s` is a *live* editable setting, `managed_config.py:67`). Check both.

### Recommended retention model

Separate **content** (sensitive) from **records** (business):

| Data | Recommended default | Configurable by |
|---|---|---|
| Job record (status, timestamps, error, client, sizes, model, stage timings) | **Never auto-deleted** (or ≥ 1–7 years) | Admin, per client |
| Result content (text/answers, sealed) | Per client, e.g. 30–90 days; then `result` set to NULL + `result_purged_at` | Admin, per client/profile |
| Upload bytes | Deleted on completion (current), optional "keep N days for retry" | Admin, per client |
| Request log | 90 days (partition drop) | Admin |
| Audit (admin actions) | ≥ 1 year, not deletable from UI | Security admin only |
| Logs / samples | 30 d / 24 h (current) | Admin |

Change D1 from `DELETE FROM ocr_jobs` to `UPDATE ocr_jobs SET result = NULL, private = <sealed minimal>,
result_purged_at = now()`. API then returns `410 result_expired` instead of `404` (backward-compatible improvement).
Add `deleted_at`/`deleted_by` (soft delete) with a separate, explicit hard-purge policy.

---

## 5. Critical bugs and security risks (prioritized)

| ID | Issue | Current | Why it matters | Fix | Files | Cx | Priority |
|---|---|---|---|---|---|---|---|
| S1 | Secrets in git | `deploy/hosted.env` (tracked, real 31–48 char values), admin password in `deploy/README.md:39`, `config/admins.hosted.yaml` | Anyone with repo access holds prod DB password, encryption key, LLM keys, API key, admin login | **Rotate all** (note: rotating `RESULT_ENCRYPTION_KEY` makes stored results unreadable — plan key versioning in `sealer.py` first), move to K8s Secret / secret manager, purge from history | `deploy/*`, `app/api/sealer.py` | M | Critical |
| S2 | Public admin + metrics + docs | Ingress routes `/` → all paths | Brute-force target; `/metrics` leaks client ids & volumes; dashboard over HTTP cookie (`ADMIN_COOKIE_SECURE=false`) | Ingress: deny `/admin`, `/metrics` publicly (separate internal ingress / IP allow-list); `docs_url=None` in prod; force secure cookie in prod | `ingress/app.yaml`, `app/api/main.py`, `app/admin/auth.py` | L | Critical |
| S3 | Result data deleted after 1 h | D1 above | Business data loss | Section 4 | `worker.py`, `store_pg.py`, new migration | M | Critical |
| S4 | No rate limiting / quotas | Only `MAX_QUEUED_JOBS`, per-client `max_queued_jobs`, per-process `extract_concurrent` semaphores | One client can saturate sync endpoints and LLM; no billing limits | Postgres-backed per-client counters (see §7) | `deps.py`, `clients.py`, migration | M | High |
| S5 | Coarse scopes | 2 scopes, jobs endpoints unscoped, experimental endpoints share scopes | Can't sell/restrict individual APIs | Permission model §6 | `clients.py`, all routes | M | High |
| S6 | Concurrency limits are per process | `threading.BoundedSemaphore` in `app.state`; `/v1/handwriting` has no client slot | Real limit = limit × replicas; handwriting can be monopolized | Global limits via Postgres advisory locks or a lease table | `extract.py`, `handwriting.py` | M | High |
| S7 | Admin login throttle per process, keyed by `request.client.host` | Behind ALB without `--forwarded-allow-ips` the host is the LB IP | Attacker can lock out `admin` for everyone; throttle resets per pod | Trust proxy headers from ALB CIDR; DB-backed throttle; optional SSO/MFA | `admin/auth.py`, Dockerfile CMD | L | High |
| S8 | Single Postgres, no backups, no TLS to DB | StatefulSet 1 replica, `postgres:17` floating tag | Data loss on disk failure; no PITR | Managed Postgres (Alibaba RDS) or CloudNativePG with WAL archiving; pin image digest | `deploy/k8s` | M | High |
| S9 | Uploads stored as `bytea` in Postgres | Up to 20 MB × `MAX_QUEUED_JOBS` | WAL/backup bloat, vacuum pressure at volume | OK at current scale; move to object storage (OSS) only when volume requires | `store_pg.py` | M | Low (now) |
| S10 | No NetworkPolicy, no Pod resource CPU limit, no PDB/HPA | k8s manifests | Noisy neighbours, no lateral-movement limits | Add NetworkPolicy (app→pg only), PDB, HPA | `deploy/k8s` | L | Medium |
| S11 | Admin RBAC | `admin` / `viewer` only | Viewer sees all clients' activity; admin can delete, rotate keys, change retention | Roles §8-H | `admin/auth.py`, `admin/routes.py` | M | Medium |
| S12 | No dependency/image scanning | CI only builds | Unknown CVEs | `pip-audit`/`uv` audit + Trivy in CI | `.github/workflows` | L | Medium |
| S13 | Duplicate jobs without Idempotency-Key | Key optional | Client retries create duplicates | Document; optionally dedupe by `(owner, sha256, options)` within a window per client setting | `routes/documents.py` | L | Low |

Verified OK (no action): IDOR on jobs (`own_job` compares owner, 404 for others), SQL injection (all values
parameterized; f-strings only interpolate fixed column lists), path traversal (uploads in memory/DB, no user paths),
upload validation (magic bytes, size, pages in `app/extractors/filetype.py`), log content (never text/filenames),
CORS (none configured → browsers blocked; fine for server-to-server), container (non-root, drop ALL, seccomp).

---

## 6. API permission management design (requirement 3)

**Approach: extend the existing registry, no new infrastructure.** The registry is already versioned, validated,
audited (`admin.config_saved`) and applied live on every replica within `CONFIG_POLL_S` (5 s) — exactly the
"no redeploy" requirement.

1. **Permission catalog in code** (`app/api/permissions.py`): one id per endpoint, with group, version, sync/async,
   experimental flag:
   `documents.create`, `jobs.read`, `jobs.delete`, `extract.run`, `handwriting.run`, `answer.create`,
   `printed_answer.create`, `arbitrator.eligibility`. Groups: `async-processing`, `sync-processing`, `jobs`,
   `experimental`. New endpoints add one line; versioned ids (`v1.extract.run`) are optional later.
2. **Enforcement**: replace `require_scope("documents")` with `require_permission("documents.create")` per route
   (backend, 403 `forbidden`, already the existing error shape). A startup check fails if a `/v1` route has no
   permission declared.
3. **Client config** (`ClientConfig`): add `permissions: list[str]` and `groups: list[str]`. Effective set =
   union. **Backward compatibility**: when `permissions` is absent, map legacy scopes —
   `documents` → documents.create, answer.create, printed_answer.create, jobs.read, jobs.delete;
   `extract` → extract.run, handwriting.run, arbitrator.eligibility; `API_KEYS` clients → all (as today).
4. **Global switch**: `disabled_apis: list[str]` in managed settings (live) → 503 `api_disabled`.
5. **Dashboard**: client editor shows the catalog as grouped checkboxes (from a new `GET /admin/api/config/apis`);
   per-client overview "effective permissions"; changes recorded as `admin.permissions_changed` with before/after diff.
6. **Prerequisite**: hosted deployment must move from `API_KEYS` to the dashboard registry (one-time: create client
   with the existing key hash; job ownership is preserved because the legacy client id is `sha256(key)[:16]`
   — keep that id).

---

## 7. Sync & async logging design (requirement 4)

**Exists today**: audit events per job lifecycle (`received, started, done, failed, requeued, fetched, deleted,
webhook.*`), sync success events (`extract.done`, `handwriting.done`, `arbitrator.done`), `request.error` for every
4xx/5xx, JSON logs with request/job/client ids, Prometheus metrics, WARNING+ logs stored 30 days.

**Missing**: one row per request (success too) for every endpoint with latency; `GET /v1/jobs` polls; status-code /
p95 per endpoint per client; token usage (LLM `usage` is not read anywhere — `app/detection/llm.py`); input/output
size on all calls; stage events for async jobs (stage only lives in RAM `Worker._active`); `job.cancelled`,
`job.retried`.

**Design**:
* New table `ocr_request_log` (migration 007), **partitioned by month** on `at`:
  `request_id, at, client_id, method, route (template, not raw path), permission, kind (sync|async|status|admin),
  status, error_code, duration_ms, bytes_in, bytes_out, job_id, model, tokens_in, tokens_out, retries, instance`.
  Index `(client_id, at)`, `(route, at)`, `(status, at)`, `(request_id)`.
* Writer: in the existing `request_context` middleware, push a dict to a bounded in-process queue; a background
  thread batch-inserts every 1 s (same pattern as `admin/logbuffer.py`). Drop-and-count when full → zero added latency.
* Token usage: capture `usage` from OpenAI-compatible responses in `LlmClient._post`, aggregate per request/job via a
  contextvar (same as `audit.collect_fallbacks`).
* Async: add `job.stage` events (`ocr`, `llm`, `crosscheck`…) with ms, plus `job.cancelled`, `job.retried`.
* Retention: drop partitions older than `REQUEST_LOG_RETENTION_DAYS` (admin-configurable).
* Dashboard: new "API requests" view with filters (client, route, date, status, request id, kind) and p50/p95/p99
  computed in SQL (`percentile_cont`).

---

## 8. Admin dashboard gap analysis (requirement 6)

| Area | Exists | Missing |
|---|---|---|
| A Clients | Create/edit/delete, enable flag, add/revoke key, webhook secret, profiles, queue & concurrency limits, usage per client (`integrations`) | Works only with registry (not `API_KEYS`); per-endpoint permissions; rate limits/quotas; soft delete; key expiry/last-used |
| B APIs | Request error counts, HTTP status mix | API catalog, global enable/disable, per-endpoint usage, latency p95/p99, sync vs async split |
| C Jobs | List/filter (range, status, client, kind, docType, error), detail + timeline, delete, active jobs, queue ages | Retry failed, cancel queued, bulk actions |
| D Documents | Search by job/request id, sha256, externalId hash | Retention status, legal hold, soft-deleted view/restore |
| E AI/OCR | `ai` view: model status, in-flight, fallbacks, accuracy (eval) | Token usage & cost, provider enable/disable, fallback model config, retries config |
| F System config | allow-listed editable settings (`managed_config.EDITABLE`), live/restart, history, restore | Allowed file types, upload size (locked), retention per client |
| G Monitoring | Overview KPIs, series, instances, alerts | p95/p99, throughput per endpoint, storage consumption by table/client |
| H Security | scrypt, CSRF, CSP, throttle, admin actions audited | Roles beyond admin/viewer; per-action permissions; MFA/SSO; session revoke; users managed only via YAML file |

Recommended roles: `viewer` (read, no client details), `operator` (jobs retry/cancel, alerts ack),
`client-admin` (clients, keys, permissions, limits), `config-admin` (settings, models, retention),
`security-admin` (admin users, audit export, hard delete). Implement as permission sets checked per route
(`admin_user` → `admin_permission("clients.write")`).

---

## 9. Multi-tenant readiness

| Capability | Status |
|---|---|
| Unique client id, name, enabled | ✅ (`clients.py`) |
| Multiple hashed keys, rotation | ✅ |
| Job/result isolation | ✅ `own_job` + owner on idempotency keys |
| Per-client profile, webhook, queue limit, concurrency | ✅ (concurrency per process ⚠) |
| Per-endpoint permissions | ❌ |
| Rate limits / quotas / storage limits | ❌ |
| Per-client retention | ⚠ via profile `result_ttl_s` only |
| Per-client usage statistics | ✅ from audit events (no latency percentiles, no tokens) |
| Hosted deployment uses registry | ❌ uses `API_KEYS` |

Model: **shared DB, `owner` column** (row-level tenancy). Sufficient; no need for schema-per-tenant. Add
Postgres row-level security only if third-party code will query the DB.

**Rate limiting without Redis**: table `ocr_client_usage (client_id, window_start, counter)` with
`INSERT … ON CONFLICT DO UPDATE SET n = n + 1 RETURNING n` (one round-trip, works across replicas). Per-minute rate
and per-day/month quotas. Redis only if request rate exceeds what Postgres handles comfortably (thousands/s).

---

## 10. Scalability & reliability

| Topic | Finding | Recommendation | Priority |
|---|---|---|---|
| Process model | 1 uvicorn worker per pod; API, workers, sync OCR in same process; sync endpoints use the default threadpool (40) | Split into `api` and `worker` Deployments from the same image (env `ROLE=api|worker`); HPA on worker by queue depth | High |
| DB pool | 10/replica; each worker thread polls every 0.5 s | Fine up to ~10 replicas; then PgBouncer | Low |
| Queue | Postgres `SKIP LOCKED`, FIFO, no priority, no per-client fairness | Add per-client fairness (round-robin by owner) so one client's backlog doesn't starve others | Medium |
| Indexes | Good partial indexes; missing `ocr_jobs (owner, created_at)` for client listing; `ocr_audit_events` grows unbounded inside 365 d, admin stats scan it | Add index; partition audit by month; pre-aggregate hourly stats | Medium |
| Timeouts | LLM 180 s, vision 300 s, Nuqta 300 s/page, handwriting 600 s/page; no overall job deadline | Add `JOB_MAX_RUNTIME_S`; fail with `timeout` | Medium |
| Retries / circuit breaker | One retry on bad LLM JSON; remote OCR retries; no circuit breaker; LLM down → every job waits full timeout | Simple breaker per backend (open after N failures, half-open probe); fail fast 503 for sync | Medium |
| Worker crash | Heartbeat + `JOB_STALE_S` requeue, `JOB_MAX_ATTEMPTS` → `worker_lost` | ✅ Good | — |
| DB disconnect | Worker loops survive; requests 500 | Add readiness fail → LB stops routing (already in `/health/ready`) ✅ | — |
| Restart | Shutdown releases jobs; webhooks in outbox | ✅ | — |
| Stuck jobs | Recovered; alert `alert_job_stuck_s` | ✅ | — |
| Idempotency | Optional key, race-safe | ✅ | — |
| Backups / DR | None in repo | WAL archiving + daily base backup + restore drill | High |
| Large PDFs | Whole file in RAM (20 MB × concurrent requests) and `bytea` | Acceptable at 20 MB; cap total in-flight bytes per pod | Low |

Do **not** add Kafka/RabbitMQ/Redis now: the Postgres queue is the right tool at this scale.

---

## 11. Infrastructure recommendations

1. Secrets: K8s Secret managed via External Secrets / Alibaba KMS; remove `deploy/hosted.env` from git.
2. Ingress: public host exposes `/v1/*` and `/health/live` only; admin on an internal ingress or IP allow-list.
3. Postgres: managed RDS (HA + PITR) or operator with backups; pin image versions.
4. Separate `api` and `worker` Deployments; PDB; HPA; CPU requests sized from `kubectl top` (current 250m is a
   placeholder per the manifest comment).
5. NetworkPolicy: app → postgres and model endpoints only.
6. CI: lint + unit tests (model-free fakes already exist: `tests/fakes_*.py`) + `pip-audit` + Trivy before push.
7. Centralized logs: ship JSON stdout to the cluster's log stack (SLS/Loki); keep DB-stored logs for the dashboard.

---

## 12. Database changes required (all additive, non-destructive)

| Migration | Change |
|---|---|
| 007 | `ocr_jobs`: `result_purged_at timestamptz`, `deleted_at timestamptz`, `deleted_by text`, `deleted_reason text`; index `(owner, created_at)` |
| 008 | `ocr_request_log` partitioned by month + indexes |
| 009 | `ocr_client_usage` (rate/quota counters) |
| 010 | `ocr_admin_users` (move users from YAML, roles, MFA secret sealed, last login), `ocr_admin_sessions` (revocation) |
| 011 | `ocr_job_stage_events` or reuse `ocr_audit_events` with `job.stage` (preferred: reuse) |
| 012 | Audit table monthly partitioning (online migration plan needed; do last) |

Registry JSON (no migration): `permissions`, `groups`, `limits.rate_per_min`, `limits.quota_per_day`,
`limits.quota_per_month`, `retention.result_days`, `retention.keep_upload_days`.

---

## 13. Testing strategy

Existing: 35 test files, ~477 test functions (largest `tests/test_api.py` 88, `test_store.py` 28, `test_admin.py` 21);
model fakes exist (`tests/fakes_answer.py`, `tests/fakes_printed.py`); `test_live_*` need real models.
**None run in CI.**

Add (all runnable without models, using the existing fakes):

* **Permissions matrix**: for every (client permission set × endpoint) assert 200/202 vs 403; test that every `/v1`
  route declares a permission.
* **Tenant isolation**: client B gets 404 on A's `GET/DELETE /v1/jobs/{id}`, idempotency keys don't collide, admin
  viewer/role restrictions.
* **Retention**: purge nulls result but keeps the record; per-client TTL; soft delete + restore; hard purge only by
  policy; audit event written for each.
* **Persistence**: restart (store close/open) keeps jobs; `worker.stop` releases jobs.
* **Concurrency**: N threads claim → each job processed once; rate-limit counters across two app instances sharing
  one DB.
* **Failure**: LLM fake raising/timeouts → breaker opens; DB down → readiness 503; worker killed → requeue → `worker_lost`.
* **Load/stress** (k6 or Locust against staging with fake/hosted models): sync p95 under limits, queue growth,
  503 `queue_full`/`busy` behaviour.
* **Security**: auth bypass on `/v1/*`, CSRF on admin writes, secrets never in responses/logs (grep assertions),
  upload fuzzing (`filetype.py`).

---

## 14. Prioritized roadmap

| Phase | Scope | Est. |
|---|---|---|
| **0 — Now (before traffic)** | Rotate & remove committed secrets (with encryption-key versioning); restrict `/admin`, `/metrics`, `/docs` at ingress; secure cookie; decide & raise `RESULT_TTL_S` as a stop-gap; configure DB backups | 2–4 days |
| **1 — Data retention** | Migration 007; purge → null-out result; soft delete; per-client retention; `410 result_expired`; dashboard retention view + storage usage | 1 week |
| **2 — Permissions** | Permission catalog + `require_permission`; legacy-scope mapping; global API switch; dashboard checkboxes; move hosted to registry | 1 week |
| **3 — Request logging** | `ocr_request_log` + async writer; token usage; stage events; dashboard requests view with p95/p99 | 1 week |
| **4 — Limits** | Rate limits & quotas (Postgres counters); global (cross-replica) concurrency; per-client queue fairness | 1 week |
| **5 — Admin RBAC** | DB-stored admin users, 5 roles, per-action checks, session revoke, optional MFA; job retry/cancel | 1–2 weeks |
| **6 — Scale & ops** | api/worker split, HPA, PDB, NetworkPolicy, circuit breakers, job deadline, audit partitioning | 1–2 weeks |
| **7 — CI & tests** | CI test + scan gates; permission/isolation/retention suites; load test on staging | parallel to 1–6 |

Backward-compatibility requirements: keep `X-Api-Key`, error shape, `GET /v1/jobs` response fields, legacy scopes
mapping, legacy client ids (`sha256(key)[:16]`) and existing sealed data readable (key versioning before rotation).
