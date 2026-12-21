"""POST /v1/arbitrator/eligibility: experimental, synchronous. Does an uploaded document show previous arbitration
cases, arbitration experience or relevant professional experience?

Text extraction as in /v1/printed/extract-and-answer (Arabic pages by Nuqta), then one call to the text LLM, whose
answer is checked by the service (app/arbitrator). Shares /v1/extract's concurrency limit (EXTRACT_MAX_CONCURRENT)
and page limit (EXTRACT_MAX_PAGES). The file is processed in memory only.
"""

import logging
import time
from contextlib import ExitStack

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api import audit
from app.api.clients import Client, ClientRegistry
from app.api.deps import (
    REJECT_STATUS,
    app_clients,
    app_settings,
    app_store,
    read_upload,
    require_permission,
    use_profile,
)
from app.api.errors import ERROR_RESPONSES, ApiError
from app.api.models import ArbitratorEligibilityResult
from app.api.routes.extract import _take_slots
from app.api.store import AuditEvent, JobStore
from app.arbitrator import LlmError, assess
from app.config import Settings
from app.extractors.filetype import FileRejected
from app.ocr.remote import OcrUnavailable
from app.printed import PrintedUnavailable

log = logging.getLogger("app.api")
router = APIRouter()


def _facts(result: dict) -> dict:
    """Metadata only: never text, quotes, reasons, numbers, the caller's name or file names."""
    return {"pages": result["file"]["pages"], "status": result["status"], "confidence": result["confidence"],
            "nameFound": result["nameFound"], "isArbitrator": result["isArbitrator"],
            "documentNumber": result["documentNumber"] is not None,
            "evidence": len(result["evidence"]),
            "verified": sum(1 for e in result["evidence"] if e["verified"]), "warnings": result.get("warnings", []),
            "model": result["processing"].get("llm")}


@router.post("/v1/arbitrator/eligibility", response_model=ArbitratorEligibilityResult, responses=ERROR_RESPONSES,
             tags=["experimental"],
             summary="Experimental: does the document show previous arbitration cases, arbitration experience or "
                     "relevant professional experience?",
             description="Synchronous. The text is extracted like `/v1/printed/extract-and-answer` (Arabic pages by "
                         "Nuqta, English pages by PaddleOCR, text layers as they are), then the text LLM decides "
                         "from the document only: `relevant`, `not_relevant`, or `insufficient_information` when the "
                         "text is missing, too short or unclear. Every `evidence` quote is checked against its page "
                         "(`verified`); a `relevant` decision without one verified quote is returned as "
                         "`insufficient_information`. At most `EXTRACT_MAX_PAGES` pages; shares "
                         "`EXTRACT_MAX_CONCURRENT` with `/v1/extract`. The file is processed in memory only. "
                         "`reasonEn` / `reasonAr`: the reason in English and Arabic. `documentNumber`: the "
                         "document's own number (رقم الدعوى، رقم القضية، رقم المنازعة or رقم الصك), read by the text "
                         "LLM and returned only when found in the text on a page that names a claim, case, dispute or "
                         "deed, else null. `name` (required): the person to check. `nameFound`: the service finds the "
                         "name in the text itself. `isArbitrator`: the person is an arbitrator or a member of the "
                         "arbitral tribunal in the document (the LLM's role, accepted only when its quote is on its "
                         "page with the name and an arbitration word). `isRelevant` is true only when the document is "
                         "relevant AND `isArbitrator` is true; otherwise `status` is `not_relevant`.")
async def arbitrator_eligibility(
        request: Request, file: UploadFile = File(...),
        profile: str | None = Form(None, description="Processing profile: one of your client's (default: its first)"),
        name: str = Form(..., max_length=200, description="The person to check (Arabic or English): must be an "
                                                          "arbitrator or a member of the arbitral tribunal in the "
                                                          "document. Required"),
        client: Client = Depends(require_permission("arbitrator.eligibility")),
        settings: Settings = Depends(app_settings),
        store: JobStore = Depends(app_store), clients: ClientRegistry = Depends(app_clients)):
    state = request.app.state
    if not (settings.printed_ar_enabled and settings.llm_enabled):
        raise ApiError(503, "arbitrator_unavailable", "arbitrator eligibility is disabled on this server")
    name = " ".join(name.split())
    if not name:
        raise ApiError(422, "invalid_request", "name must not be blank")
    prof = use_profile(clients, client, profile)
    if not prof.return_text:  # the reason and evidence quote the document
        raise ApiError(403, "forbidden", f"profile {prof.name} returns no text")
    with ExitStack() as slots:  # released when the request ends
        await run_in_threadpool(_take_slots, slots, request, client, settings)  # may query PostgreSQL
        data, mime = await read_upload(file, settings)
        t0 = time.perf_counter()
        status, pages = "failed", 0
        try:
            result = await run_in_threadpool(assess, data, file.filename or "", state.services, name,
                                             settings.extract_max_pages, None if prof.is_default else prof)
            status, pages = "done", result["file"]["pages"]
            facts = {"endpoint": "arbitrator-eligibility", **audit.file_facts(data, mime),
                     "ms": round((time.perf_counter() - t0) * 1000), **_facts(result)}
            await run_in_threadpool(audit.record_safely, store, AuditEvent(
                audit.ARBITRATOR_DONE, client.id, None, request.state.request_id, facts), state.metrics)
            return result
        except FileRejected as e:
            status = "rejected"
            msg = str(e)
            if e.code == "too_many_pages":
                msg += f"; at most {settings.extract_max_pages} pages"
            raise ApiError(REJECT_STATUS.get(e.code, 400), e.code, msg) from None
        except (PrintedUnavailable, OcrUnavailable) as e:  # their messages never contain document content
            status = "unavailable"
            raise ApiError(503, e.code, str(e)) from None
        except LlmError:  # its message never contains content, but say only what failed
            status = "unavailable"
            raise ApiError(503, "llm_unavailable", "the text model is unreachable or its reply was unusable, "
                                                   "retry later") from None
        except Exception as e:  # noqa: BLE001 - never leak details (they may contain document content)
            log.error("arbitrator failed error=%s client=%s req=%s", type(e).__name__, client.id,
                      request.state.request_id)
            raise ApiError(500, "internal_error", "processing failed") from None
        finally:
            log.info("arbitrator finished client=%s bytes=%d pages=%d ms=%d status=%s req=%s", client.id, len(data),
                     pages, (time.perf_counter() - t0) * 1000, status, request.state.request_id)
