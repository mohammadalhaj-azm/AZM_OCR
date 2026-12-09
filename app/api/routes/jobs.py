"""GET /v1/jobs/{job_id} (status + result, with optional long-poll), DELETE /v1/jobs/{job_id} and
POST /v1/jobs/{job_id}/cancel."""

import asyncio
import time

from fastapi import APIRouter, Depends, Query, Request
from fastapi.concurrency import run_in_threadpool

from app.api import audit
from app.api.clients import Client
from app.api.deps import app_settings, app_store, own_job, require_permission
from app.api.errors import ERROR_RESPONSES, ApiError
from app.api.models import JobView
from app.api.store import FINAL, AuditEvent, JobStore
from app.config import Settings

router = APIRouter()
POLL_STEP_S = 0.25


@router.get("/v1/jobs/{job_id}", response_model=JobView, responses=ERROR_RESPONSES,
            summary="Job status, and the result when done",
            description="With `wait=N` (seconds, at most MAX_WAIT_S) the request is held until the job is done or "
                        "failed, or N seconds pass (long-polling: no client-side polling loop needed). A finished "
                        "job's result is kept for `RESULT_TTL_S` (or the client's / profile's `result_ttl_s`); "
                        "after that the answer is 410 `result_expired` (the job record itself is kept).")
async def get_job(request: Request, job_id: str, wait: float = Query(0, ge=0, le=3600),
                  client: Client = Depends(require_permission("jobs.read")),
                  settings: Settings = Depends(app_settings),
                  store: JobStore = Depends(app_store)):
    owner = client.id
    job = await run_in_threadpool(own_job, store, job_id, owner)
    end = time.monotonic() + min(wait, settings.max_wait_s)
    while job.status not in FINAL and time.monotonic() < end:
        await asyncio.sleep(min(POLL_STEP_S, max(0.0, end - time.monotonic())))
        job = await run_in_threadpool(own_job, store, job_id, owner)
    if job.result_purged_at is not None:
        raise ApiError(410, "result_expired", "the job's result was removed by retention")
    view = _view(job)
    if job.status in FINAL:  # the result (or error) was handed out
        await run_in_threadpool(audit.record_safely, store, AuditEvent(
            audit.FETCHED, owner, job.id, request.state.request_id, {"status": job.status}), request.app.state.metrics)
    return view


@router.delete("/v1/jobs/{job_id}", status_code=204, responses=ERROR_RESPONSES,
               summary="Delete a job and its result now",
               description="The result, file name and metadata are removed at once (a job not finished yet is not "
                           "processed). A record without content (status, times) is kept for the audit trail; the "
                           "job then answers 404.")
def delete_job(request: Request, job_id: str, client: Client = Depends(require_permission("jobs.delete")),
               store: JobStore = Depends(app_store)):
    job = own_job(store, job_id, client.id)
    # also its upload and idempotency key; the audit event is written with the deletion
    store.delete(job.id, AuditEvent(audit.DELETED, client.id, job.id, request.state.request_id, {"by": "client"}),
                 by="client")


@router.post("/v1/jobs/{job_id}/cancel", response_model=JobView, responses=ERROR_RESPONSES,
             summary="Cancel a queued job",
             description="A job that no worker has taken yet fails with error code `cancelled`; its file is "
                         "deleted and its webhook (if any) is sent. A job already processing or finished can't be "
                         "cancelled: `409 not_cancellable`.")
def cancel_job(request: Request, job_id: str, client: Client = Depends(require_permission("jobs.cancel")),
               store: JobStore = Depends(app_store)):
    job = own_job(store, job_id, client.id)
    done = store.cancel(job.id, AuditEvent(audit.CANCELLED, client.id, job.id, request.state.request_id,
                                           {"by": "client"}))
    if done is None:
        raise ApiError(409, "not_cancellable", "only a queued job can be cancelled")
    if done.callback_url:
        request.app.state.dispatcher.wake()
    return _view(done)


def _view(job) -> dict:
    view: dict = {"jobId": job.id, "status": job.status}
    if job.external_id:
        view["externalId"] = job.external_id
    if job.metadata:
        view["metadata"] = job.metadata
    if job.status == "done" and job.result:
        view.update(job.result)
    if job.status == "failed":
        view["error"] = job.error
    if job.webhook:
        view["webhook"] = job.webhook
    return view

