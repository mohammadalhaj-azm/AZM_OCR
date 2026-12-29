"""REST API: async document jobs (OCR + ID detection) and synchronous text-only extraction.

    uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000

`create_app` wires settings, the job store, the worker and the webhook dispatcher. The endpoints are in
`app/api/routes/`, shared dependencies in `app/api/deps.py`, the middleware in `app/api/middleware.py`.
With ADMIN_USERS_FILE set, the admin dashboard (`app/admin`) is mounted at /admin.
"""

import logging
import threading
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI
from starlette.formparsers import MultiPartParser

from app import __version__, logs
from app.api import audit, errors, middleware, webhook
from app.api.clients import load_clients
from app.api.deps import max_request_bytes
from app.api.limits import Limiter
from app.api.metrics import Metrics
from app.api.requestlog import RequestLog
from app.api.routes import answer, arbitrator, documents, extract, handwriting, health, jobs, llm_gateway, printed
from app.api.store import JobStore, make_store
from app.api.worker import AnalyzeFn, Worker
from app.config import ConfigError, Settings, get_settings
from app.handwriting import HandwritingService
from app.pipeline import Services, analyze
from app.printed import PrintedService
from app.privacy import apply_offline_env

log = logging.getLogger("app.api")


def keep_uploads_in_memory(max_body: int) -> None:
    """Starlette writes multipart files over 1 MB to a temp file on disk while it parses the request. Raise that
    threshold to the largest accepted request, so uploads stay in RAM until they are processed (or rejected).
    Larger bodies never get that far: the upload routes stop reading at `max_body` (see create_app)."""
    MultiPartParser.spool_max_size = max(MultiPartParser.spool_max_size, max_body)


def create_app(settings: Settings | None = None, services: Any = None, analyze_fn: AnalyzeFn = analyze,
               store: JobStore | None = None, webhook_transport: httpx.BaseTransport | None = None,
               handwriting_service: HandwritingService | None = None,
               printed_service: PrintedService | None = None,
               llm_gateway_transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or get_settings()
    clients = load_clients(settings)  # CLIENTS_FILE, or API_KEYS; ConfigError when invalid
    # ENVIRONMENT=production: refuse to start with an unsafe configuration
    settings.check_production(clients.production_problems())
    apply_offline_env()
    logs.configure(settings.log_format, settings.log_level)
    store = store or make_store(settings)
    if settings.service_role == "api" and settings.job_store != "postgres":
        raise ConfigError("SERVICE_ROLE=api needs JOB_STORE=postgres (a separate worker must see the jobs)")
    # Experimental handwriting OCR: its own service, separate from the pipeline (ConfigError when misconfigured)
    hw = handwriting_service or HandwritingService(settings)
    # Experimental printed Arabic OCR (Nuqta), used by printed extract-and-answer (ConfigError when misconfigured)
    pr = printed_service or PrintedService(settings)
    metrics = Metrics()
    max_body = max_request_bytes(settings)
    keep_uploads_in_memory(max_body)
    admin = None
    if settings.admin_enabled:
        from app.admin import AdminRuntime

        admin = AdminRuntime(settings, store, clients, metrics)  # ConfigError for an invalid ADMIN_USERS_FILE

    def on_fallback(stage: str) -> None:
        metrics.llm_fallback(stage)  # ocr_llm_fallbacks_total
        audit.note_fallback(stage)  # recorded with the job (job.done `fallbacks`)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        enabled = sum(1 for c in clients.clients if c.enabled)
        log.info("clients loaded source=%s clients=%d enabled=%d", clients.source, len(clients.clients), enabled)
        if not enabled:
            log.warning("no API key or enabled client configured: all /v1 requests will be rejected")
        store.open()
        if admin is not None:
            admin.prepare(app)  # dashboard-managed configuration, before the services start
        svc = services or Services.create(settings)
        if hasattr(svc, "report_fallbacks"):
            svc.report_fallbacks(on_fallback)
        if hasattr(svc, "handwriting") and svc.handwriting is None:
            svc.handwriting = hw  # extract-and-answer reads handwritten pages with the same model instance
        if hasattr(svc, "printed") and svc.printed is None:
            svc.printed = pr
        client = httpx.Client(timeout=settings.webhook_timeout_s, transport=webhook_transport)
        dispatcher = webhook.Dispatcher(store, client, clients, settings, metrics)  # sends due webhooks from the store
        worker = Worker(settings, store, analyze_fn, svc, dispatcher, metrics)
        worker.limiter = app.state.limiter
        app.state.request_log.instance = worker.worker_id
        app.state.request_log.start()
        app.state.services, app.state.worker, app.state.dispatcher = svc, worker, dispatcher
        app.state.llm_gateway = llm_gateway.LlmGateway(settings, llm_gateway_transport)
        if settings.service_role != "api":  # api: requests only; worker replicas process jobs and send webhooks
            dispatcher.start()
            worker.start()
        else:
            log.info("service role api: no job worker and no webhook dispatcher in this process")
        if hw.enabled and settings.handwriting_warmup:
            threading.Thread(target=hw.warmup, name="handwriting-warmup", daemon=True).start()
        if pr.enabled and settings.printed_ar_warmup:
            threading.Thread(target=pr.warmup, name="printed-warmup", daemon=True).start()
        if admin is not None:
            admin.start(app)
        yield
        await app.state.llm_gateway.close()
        if admin is not None:
            admin.stop()
        worker.stop()  # unfinished jobs go back to the queue
        app.state.request_log.stop()  # writes what is still queued
        dispatcher.stop()  # pending webhooks stay in the store
        client.close()
        hw.close()
        pr.close()
        store.close()

    app = FastAPI(title="OCR + ID detection", version=__version__, lifespan=lifespan,
                  description="Local, privacy-first text extraction (Arabic/English) and identity-document detection. "
                              "All `/v1` endpoints need the `X-Api-Key` header. Every error has the shape "
                              '`{"error": {"code", "message", "requestId"}}`; send `X-Request-Id` to correlate.')
    app.state.settings, app.state.store, app.state.metrics = settings, store, metrics
    app.state.clients, app.state.analyze_fn, app.state.admin = clients, analyze_fn, admin
    app.state.handwriting = hw
    app.state.printed = pr
    app.state.ref_hash = audit.ref_hasher(settings)  # externalId -> its hash in the audit trail
    app.state.limiter = Limiter(store)  # per-client rate limits, quotas and cluster-wide sync slots
    app.state.request_log = RequestLog(store, settings)  # one row per /v1 request (dashboard)
    app.state.extract_slots = threading.BoundedSemaphore(max(1, settings.extract_max_concurrent))
    app.state.client_extract_slots = {c.id: threading.BoundedSemaphore(c.extract_concurrent)
                                      for c in clients.clients if c.extract_concurrent}
    errors.install(app)
    middleware.install(app, settings, clients, metrics)

    # The middleware rejects a too-large Content-Length up front; the route limit also stops chunked uploads
    # (no Content-Length) once they pass max_body, with the usual 413 too_large error.
    app.include_router(documents.router, max_body_size=max_body)
    app.include_router(extract.router, max_body_size=max_body)
    app.include_router(handwriting.router, max_body_size=max_body)  # experimental
    app.include_router(answer.router, max_body_size=max_body)  # experimental
    app.include_router(printed.router, max_body_size=max_body)  # experimental
    app.include_router(arbitrator.router, max_body_size=max_body)  # experimental
    app.include_router(llm_gateway.router, max_body_size=max_body)  # internal, temporary (ARTEX tests)
    app.include_router(jobs.router)
    app.include_router(health.router)
    app.include_router(handwriting.status_router)
    app.include_router(printed.status_router)
    if settings.metrics_enabled:
        app.include_router(health.metrics_router)
    _check_permissions(app)
    if admin is not None:
        from app.admin import install

        install(app, admin)
    return app


def api_routes(routes) -> list:
    """Every APIRoute, also inside included routers (FastAPI keeps those nested)."""
    from fastapi.routing import APIRoute

    out = []
    for route in routes:
        if isinstance(route, APIRoute):
            out.append(route)
        elif getattr(route, "original_router", None) is not None:
            out.extend(api_routes(route.original_router.routes))
    return out


def route_permissions(app: FastAPI) -> dict[tuple[str, str], list[str]]:
    """(method, path) of every /v1 route -> the permissions it declares."""
    out = {}
    for route in api_routes(app.routes):
        if route.path.startswith("/v1/"):
            found = [d.call.permission for d in route.dependant.dependencies if hasattr(d.call, "permission")]
            for method in route.methods:
                out[(method, route.path)] = found
    return out


def _check_permissions(app: FastAPI) -> None:
    """Every /v1 endpoint must declare exactly one permission (app/api/permissions.py)."""
    routes = route_permissions(app)
    if not routes:
        raise RuntimeError("no /v1 routes found: the permission check can't see them")
    for (method, path), found in routes.items():
        if len(found) != 1:
            raise RuntimeError(f"{method} {path} must declare exactly one permission (require_permission)")


app = create_app()
