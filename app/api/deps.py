"""Shared FastAPI dependencies and helpers: authentication, permissions, job ownership, upload reading.

Everything per-app (settings, store, clients, metrics, services) lives on `request.app.state`, set by `create_app`.
"""

import hmac
from collections.abc import Callable, Mapping

from fastapi import Depends, Request, UploadFile
from fastapi.security import APIKeyHeader

from app.api import permissions as perms
from app.api.clients import Client, ClientRegistry
from app.api.errors import ApiError
from app.api.store import Job, JobStore
from app.config import Settings
from app.extractors.filetype import FileRejected, validate_upload
from app.profiles import Profile

api_key_header = APIKeyHeader(name="X-Api-Key", auto_error=False)
LLM_GATEWAY_PREFIX = "/v1/llm/"
CHUNK = 1024 * 1024
MULTIPART_OVERHEAD = 64 * 1024  # boundaries, part headers and the small form fields next to the file
REJECT_STATUS = {"too_large": 413, "too_many_pages": 413, "unsupported_type": 415}  # other FileRejected -> 400


def max_request_bytes(settings: Settings) -> int:
    """Largest request body the upload endpoints accept: the file plus multipart overhead."""
    return settings.max_upload_bytes + MULTIPART_OVERHEAD


def retry_after(settings: Settings) -> dict[str, str]:
    return {"Retry-After": str(max(1, settings.retry_after_s))}


def app_settings(request: Request) -> Settings:
    return request.app.state.settings


def app_store(request: Request) -> JobStore:
    return request.app.state.store


def app_clients(request: Request) -> ClientRegistry:
    return request.app.state.clients


def request_key(headers: Mapping[str, str], path: str) -> str | None:
    """The API key of a request: X-Api-Key. On the LLM gateway also `Authorization: Bearer`, the only form
    OpenAI-compatible tools send."""
    key = headers.get("x-api-key")
    if key or not path.startswith(LLM_GATEWAY_PREFIX):
        return key
    scheme, _, token = (headers.get("authorization") or "").partition(" ")
    return token.strip() or None if scheme.lower() == "bearer" else None


def require_client(request: Request, _: str | None = Depends(api_key_header),  # for the OpenAPI security scheme
                   clients: ClientRegistry = Depends(app_clients)) -> Client:
    client = clients.authenticate(request_key(request.headers, request.url.path))
    if client is None:  # unknown key, or a disabled client: the same answer
        raise ApiError(401, "unauthorized", "invalid or missing X-Api-Key")
    request.state.client = client  # for the audit trail of errors (middleware)
    return client


def disabled_apis(settings: Settings) -> set[str]:
    return {p.strip() for p in settings.disabled_apis.split(",") if p.strip()}


def require_permission(permission: str) -> Callable[..., Client]:
    """Dependency: the authenticated client, which must have `permission` (403 otherwise); 503 `api_disabled` when
    the endpoint is switched off for everyone (DISABLED_APIS); 429 over the client's rate limit or quota. Every /v1
    route has one (checked by create_app)."""
    if permission not in perms.PERMISSIONS:
        raise ValueError(f"unknown permission {permission}")

    def check(request: Request, client: Client = Depends(require_client)) -> Client:
        request.state.permission = permission  # for the request log
        if permission in disabled_apis(request.app.state.settings):
            raise ApiError(503, "api_disabled", "this endpoint is switched off on this server")
        if permission not in client.permissions:
            raise ApiError(403, "forbidden", f"this API key may not use this endpoint (permission {permission})")
        limiter = getattr(request.app.state, "limiter", None)
        if limiter is not None:
            limiter.check(client, perms.PERMISSIONS[permission])  # 429 when over the client's rate or quota
        return client

    check.permission = permission
    return check


def use_profile(clients: ClientRegistry, client: Client, requested: str | None) -> Profile:
    """The processing profile of a request; 403 if the client may not use the requested one (unknown names get the
    same answer, so other clients' profiles stay private)."""
    profile = clients.profile_for(client, requested)
    if profile is None:
        raise ApiError(403, "forbidden", "this API key may not use the requested profile")  # never echo values
    return profile


def own_job(store: JobStore, job_id: str, owner: str) -> Job:
    job = store.get(job_id)
    if job is None or not hmac.compare_digest(job.owner, owner):
        raise ApiError(404, "not_found", "job not found")  # also for other clients' jobs: don't reveal existence
    return job


async def read_upload(file: UploadFile, settings: Settings) -> tuple[bytes, str]:
    """Read the upload in chunks (size-limited) and check its type: (bytes, MIME type by magic bytes).
    HTTP errors for unusable files."""
    chunks, size = [], 0
    while chunk := await file.read(CHUNK):
        size += len(chunk)
        if size > settings.max_upload_bytes:
            raise ApiError(413, "too_large", "file too large")
        chunks.append(chunk)
    data = b"".join(chunks)
    try:
        mime = validate_upload(data, settings.max_upload_bytes)
    except FileRejected as e:
        raise ApiError(REJECT_STATUS.get(e.code, 400), e.code, str(e)) from None
    return data, mime
