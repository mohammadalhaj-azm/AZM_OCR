# Changelog

Changes that client systems can see. The API contract is `/v1`, and within it changes are only additive (see
[INTEGRATION.md §14](INTEGRATION.md#14-api-versioning-and-compatibility)). The full contract is
[`openapi.json`](openapi.json).

## Unreleased

### Changed
- **Retention keeps job records.** `GET /v1/jobs/{id}` for a job whose result was removed by retention
  (`RESULT_TTL_S`, or your client's / profile's time) now answers **`410 result_expired`** instead of
  `404 not_found`. Unknown, deleted and other clients' jobs still answer `404`. Clients that treat every non-2xx as
  "result gone" need no change; clients that test for exactly `404` should also accept `410`.
- `DELETE /v1/jobs/{id}` removes the result, file name and metadata at once as before; the service now keeps a record
  without content (status, times) for its audit trail.
- **Per-endpoint permissions.** The operator can now allow each endpoint separately per API key. Existing keys keep
  exactly the endpoints they had (the old `documents` / `extract` scopes map to the same endpoints). A key without
  permission for an endpoint gets `403 forbidden`, as before.

### Added
- **`POST /v1/jobs/{jobId}/cancel`**: a job not yet taken by a worker fails with error code `cancelled` (its file is
  deleted, its webhook is sent). A job already processing or finished answers `409 not_cancellable`.
- New error codes: `429 rate_limited` and `429 quota_exceeded` (only when the operator sets a rate limit or quota for
  your key; retry after `Retry-After`), `503 api_disabled` (the operator switched an endpoint off), and the failed-job
  codes `cancelled` and `timeout` (the job took longer than the operator's time limit).

### Added (experimental)
- **`POST /v1/arbitrator/eligibility`** (breaking, experimental endpoint): `reason` is renamed `reasonEn`, and the
  new `reasonAr` holds the same reason in Arabic. New field `documentNumber`: the document's own number (رقم الدعوى،
  رقم القضية، رقم المنازعة or رقم الصك), read by the text LLM and returned only when found in the document text, otherwise
  `null`. New **required** form field `name` (missing or blank: `422 invalid_request`): the person to check. The
  service looks for it in the text (`nameFound`; first and family name must match, middle names may be missing on
  either side, leading titles are ignored), and checks that the document shows that person as an arbitrator or a
  member of the arbitral tribunal (`isArbitrator`). `isRelevant` is now `true` only when the document is relevant
  **and** `isArbitrator` is true; otherwise `status` is `not_relevant` with the reason, and `confidence` is `null`.
- **`POST /v1/arbitrator/eligibility`**: arbitration case documents themselves (appointment letters, awards, court
  rulings appointing an arbitrator, tribunal minutes) now count as `relevant`, also with anonymised names; before, the
  model treated them as "not a CV". New fields `confidence` (0.05-0.95, computed by the service from the verified
  evidence, `null` for `insufficient_information`) and `confidenceLevel` (`high` / `medium` / `low`), and the warning
  `evidence_conflict` (a `not_relevant` decision whose own verified quotes mention arbitration).
- **`POST /v1/handwriting`** reads handwritten Arabic and English. It is **experimental**: it may change or be
  removed while it is evaluated, and the additive-only rule of §14 does not apply to it yet. It is off unless the
  operator turns it on (`503 handwriting_unavailable` otherwise), needs the `extract` scope, and has its own result
  model (`HandwritingResult`: `pages[].confidence` is always `null`). `GET /health/handwriting` reports its status.
- New error code `handwriting_unavailable` (503), returned by this endpoint only.
- **`POST /v1/extract-and-answer`** (experimental, async job, `documents` scope): routes each page to printed-text OCR
  or the handwriting model, corrects and formats the text with the local AI model (numbers, dates and IDs are never
  changed), lists review items, and answers optional `questions` from the document only, with verified page
  citations. Results come from `GET /v1/jobs/{id}` with these additional fields: `correctedText`, `routing`,
  `review`, `correction`, `answers`, `warnings`, and per page `engine`, `route`, `readings`, `correctedText`,
  `changes`, `warnings`. They appear only in this endpoint's results.
- New error code `answer_unavailable` (503), returned by this endpoint only.
- **`POST /v1/arbitrator/eligibility`** (experimental, synchronous, `extract` scope): upload a document (an
  arbitrator's CV or record of cases) and get `{isRelevant, status, reason, evidence}`. `status` is `relevant`,
  `not_relevant` or `insufficient_information`. The text is extracted with Nuqta (Arabic) or PaddleOCR, and the text
  LLM decides from it. Every evidence quote is checked against its page (`verified`). Its own result model is
  `ArbitratorEligibilityResult`.
- New error codes `arbitrator_unavailable` and `llm_unavailable` (503), returned by this endpoint only.
  `printed_ar_unavailable` (503) is also returned synchronously by it.
- Nothing changes in `/v1/extract`, `/v1/documents`, `/v1/jobs` or their results (the OpenAPI schemas gain optional
  fields only).

## 0.4.0 (2026-11-21)

### Added
- Nothing changes for client systems: the `/v1` API and the webhooks are as in 0.3.0. This release adds an admin
  dashboard for the service's operators (README, "Admin dashboard"). Your system's id, request counts, errors and
  webhook outcomes are visible to them, never the content of your documents.

## 0.3.0 (2026-11-21)

### Added
- **`processing` in every result:** the service version, and the OCR models, ID-rules version and AI models that
  produced it. Store it with the result if you need to explain a decision later.
- **Typed response schemas** in the OpenAPI document: `file`, `pages`, `lines`, `idDetection`, `mrz`, `error`, `webhook`,
  `processing` and their value lists. The JSON itself is unchanged. Regenerate your client to get the types.
- **`403 forbidden`:** your key may not use that endpoint (each client system gets only the endpoints it needs).
- **Per-client limits:** `503 queue_full` and `503 busy` can also mean that your own share is used up. Retry after
  `Retry-After`, as before.
- **`version`** in `GET /health` and `GET /health/ready`.
- **Processing profiles:** the optional `profile` request field (on `/v1/documents` and `/v1/extract`) picks one of
  the profiles set up for your system. `processing.profile` names the profile used, and `processing.withheld` lists
  data a profile left out (`text`, `mrz`). A profile you may not use gets `403 forbidden`.
- `includeBoxes` may be left out: the default is then your profile's (normally `false`, as before).

### Changed
- **Webhooks are retried for up to 24 hours** (2 s, doubling up to 1 h between attempts), also across restarts of the
  service. Before: 3 attempts within seconds. The `deliveryId` stays the same for every attempt: keep de-duplicating
  on it.
- **With a webhook, the result is kept until 1 hour after the webhook was delivered** (or given up). Before: 1 hour after
  the job finished.
- **Webhook secrets and callback hosts can be per client system.** If you get your own secret, verify our callbacks
  with it.
- **Request bodies over the upload limit are rejected while they stream in** (`413 too_large`), also without a
  `Content-Length` header.
- The `message` of `callback_not_allowed` errors changed. The code did not.

## 0.2.0

The first versioned API: `POST /v1/documents` (async, with ID detection), `POST /v1/extract` (sync, text only),
`GET/DELETE /v1/jobs/{jobId}` with long-poll, signed webhooks, `Idempotency-Key`, `externalId` / `metadata`, and one
error envelope with stable codes.
