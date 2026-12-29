"""LLM gateway: the service's text LLM (LLM_BASE_URL / LLM_TEXT_MODEL) for tools outside its network, over the OpenAI
chat completions protocol.

    POST /v1/llm/chat/completions
    GET  /v1/llm/models

On by default; LLM_GATEWAY_ENABLED=false (or the dashboard, live) switches it off. API_KEYS entries can use it; a
registry client needs the permissions `llm.chat` / `llm.models` granted by name (no legacy scope has them). Only the
text model can be reached, with the service's own key, which is never shown. Internal and meant to be removed again
after the ARTEX tests: left out of the OpenAPI contract, see the README for what belongs to it.

The LLM server is shared with OCR, so at most LLM_GATEWAY_MAX_CONCURRENT calls per replica are in flight.
Never logs prompts or replies: only status, size and timing.
"""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response, StreamingResponse

from app.api import audit
from app.api.clients import Client
from app.api.deps import app_settings, require_permission, retry_after
from app.api.errors import ApiError
from app.config import Settings

log = logging.getLogger("app.api")
router = APIRouter(include_in_schema=False)

SLOT_WAIT_S = 30  # wait this long for a free slot, then 503 busy (load balancers often give up after 60 s)
KEEPALIVE_S = 10  # an SSE comment after this much silence, so proxies don't drop the stream during a long prefill
CLIENT_STALL_S = 60  # a client that stops reading for this long loses its stream (and frees its slot)
PASS_THROUGH = {400, 404, 413, 422}  # the caller's own mistakes: context too long, tools not supported, ...
MODEL_FIELDS = ("id", "object", "created", "owned_by", "max_model_len")


class LlmGateway:
    """The connection to the LLM server and the slots, one per process. Created inside the event loop."""

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.http = httpx.AsyncClient(
            base_url=settings.llm_base_url, transport=transport,
            timeout=httpx.Timeout(settings.llm_gateway_timeout_s, connect=10),
            # identity: the relay looks at event boundaries, so the stream must not be compressed
            headers={"Authorization": f"Bearer {settings.llm_api_key}", "Accept-Encoding": "identity"})
        self.slots = asyncio.Semaphore(max(1, settings.llm_gateway_max_concurrent))
        self.tasks: set[asyncio.Task] = set()  # asyncio keeps only weak references to tasks

    async def close(self) -> None:
        for task in list(self.tasks):
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.http.aclose()


def _gateway(request: Request, settings: Settings) -> LlmGateway:
    if not (settings.llm_gateway_enabled and settings.llm_enabled):
        raise ApiError(503, "api_disabled", "the LLM gateway is switched off on this server (LLM_GATEWAY_ENABLED)")
    return request.app.state.llm_gateway


def _unavailable(settings: Settings, message: str = "the LLM server is unreachable or failed") -> ApiError:
    return ApiError(503, "llm_unavailable", message, retry_after(settings))


async def _payload(request: Request, settings: Settings) -> dict:
    try:
        body = json.loads(await request.body())
    except (ValueError, RecursionError):
        body = None
    if not isinstance(body, dict):
        raise ApiError(422, "invalid_request", "the body must be a JSON object")
    if body.get("model") != settings.llm_text_model:
        raise ApiError(422, "invalid_request", f"unknown model: this gateway serves only {settings.llm_text_model}")
    extra = json.loads(settings.llm_extra_body) if settings.llm_extra_body else {}
    return {**extra, **body}  # the service's defaults (e.g. thinking off); what the caller sends wins


async def _refused(resp: httpx.Response, settings: Settings) -> ApiError:
    """The error for a non-200 reply. The caller needs the server's reason for its own mistakes (for example the
    context length, or a server started without tool calling); anything else is reported as unavailable."""
    status = resp.status_code
    if status not in PASS_THROUGH:
        log.warning("llm gateway: the LLM server answered status=%d", status)
        return _unavailable(settings)
    try:
        data = json.loads(await resp.aread())
        message = (data.get("error") or {}).get("message") or data.get("message")
    except (ValueError, AttributeError):
        message = None
    return ApiError(status, "invalid_request", str(message or "the LLM server refused the request")[:1000])


def _relay(gw: LlmGateway, resp: httpx.Response, done: Callable[[str, int], None]) -> AsyncIterator[bytes]:
    """The reply's bytes unchanged, plus keep-alive comments between events. A task of its own reads the server and
    always closes the reply and calls `done`, even if the client disconnects or never starts reading."""
    queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=64)

    async def pump() -> None:
        status, size, tail = "client_gone", 0, b""
        try:
            try:
                async for chunk in resp.aiter_raw():
                    size, tail = size + len(chunk), (tail + chunk)[-2:]
                    await asyncio.wait_for(queue.put(chunk), CLIENT_STALL_S)
                status = "done"
            except httpx.HTTPError as e:  # after the 200: report it as an event, or a cut reply looks complete
                status = type(e).__name__
                event = {"error": {"message": "the LLM server stopped replying", "code": 503}}
                start = b"" if tail in (b"", b"\n\n") else b"\n\n"
                await asyncio.wait_for(queue.put(start + b"data: " + json.dumps(event).encode() + b"\n\n"),
                                       CLIENT_STALL_S)
            await asyncio.wait_for(queue.put(None), CLIENT_STALL_S)
        except TimeoutError:
            pass  # the client stopped reading
        finally:
            done(status, size)
            await resp.aclose()  # also makes the server stop generating

    task = asyncio.create_task(pump())
    gw.tasks.add(task)
    task.add_done_callback(gw.tasks.discard)

    async def stream() -> AsyncIterator[bytes]:
        tail = b"\n\n"
        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(queue.get(), KEEPALIVE_S)
                except TimeoutError:
                    if tail == b"\n\n":  # never inside an event
                        yield b": keep-alive\n\n"
                    continue
                if chunk is None:
                    return
                tail = (tail + chunk)[-2:]
                yield chunk
        finally:
            task.cancel()  # no effect when the reply is complete

    return stream()


@router.post("/v1/llm/chat/completions")
async def chat_completions(request: Request, client: Client = Depends(require_permission("llm.chat")),
                           settings: Settings = Depends(app_settings)):
    gw = _gateway(request, settings)
    payload = await _payload(request, settings)
    try:
        await asyncio.wait_for(gw.slots.acquire(), SLOT_WAIT_S)
    except TimeoutError:
        raise ApiError(503, "busy", "the LLM gateway is busy, retry later", retry_after(settings)) from None
    t0, rid, streaming = time.perf_counter(), request.state.request_id, False

    def done(status: str, size: int) -> None:
        gw.slots.release()
        log.info("llm gateway finished client=%s status=%s bytes=%d ms=%d req=%s", client.id, status, size,
                 (time.perf_counter() - t0) * 1000, rid)

    status, size, resp = "failed", 0, None
    try:
        resp = await gw.http.send(gw.http.build_request("POST", "/chat/completions", json=payload), stream=True)
        if resp.status_code != 200:
            status = f"http_{resp.status_code}"
            raise await _refused(resp, settings)
        if payload.get("stream") is True:
            body = _relay(gw, resp, done)
            streaming = True  # from here on the relay frees the slot and closes the reply
            return StreamingResponse(body, media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        content = await resp.aread()
        status, size = "done", len(content)
        try:
            audit.note_usage(settings.llm_text_model, json.loads(content).get("usage"))  # tokens, request log
        except (ValueError, AttributeError):
            pass
        return Response(content, media_type="application/json")
    except httpx.HTTPError as e:
        status = type(e).__name__
        raise _unavailable(settings) from None
    finally:
        if not streaming:
            done(status, size)
            if resp is not None:
                await resp.aclose()


@router.get("/v1/llm/models")
async def list_models(request: Request, client: Client = Depends(require_permission("llm.models")),
                      settings: Settings = Depends(app_settings)):
    """The text model only, with its context length (`max_model_len`) when the server reports it."""
    gw = _gateway(request, settings)
    try:
        resp = await gw.http.get("/models", timeout=10)
        resp.raise_for_status()
        served = [m for m in resp.json()["data"] if m["id"] == settings.llm_text_model]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise _unavailable(settings) from None
    return {"object": "list", "data": [{k: m[k] for k in MODEL_FIELDS if k in m} for m in served]}
