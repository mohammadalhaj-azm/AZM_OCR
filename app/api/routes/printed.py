"""POST /v1/printed/extract-and-answer (experimental): printed Arabic/English documents, as an async job.

Arabic pages are read by Nuqta-Arabic-OCR-4B and cross-checked with PaddleOCR, English pages by PaddleOCR; then the
questions are answered from the document with verified citations (app/printed, app/answer). Same job machinery as
/v1/documents and /v1/extract-and-answer (queue limits, Idempotency-Key, callbackUrl, externalId, metadata, profiles,
encrypted storage, GET /v1/jobs/{id}).
"""

from fastapi import APIRouter, Depends, File, Form, Header, Request, Response, UploadFile

from app.api.clients import Client, ClientRegistry
from app.api.deps import app_clients, app_settings, app_store, require_scope, use_profile
from app.api.errors import ERROR_RESPONSES, ApiError
from app.api.models import JobCreated
from app.api.routes.documents import MAX_EXTERNAL_ID, MAX_METADATA_BYTES, queue_job
from app.api.store import JobStore
from app.config import Settings
from app.printed import LANGS, PRINTED_TASK, PrintedOptions

router = APIRouter()
status_router = APIRouter()


@router.post("/v1/printed/extract-and-answer", status_code=202, response_model=JobCreated,
             responses=ERROR_RESPONSES, tags=["experimental"],
             summary="Experimental: printed Arabic/English documents: extract the text (Arabic pages by a document "
                     "VLM, cross-checked with PaddleOCR), flag what needs review and answer questions (async job)",
             description="Every scanned page or image is read by PaddleOCR first; its reading decides the page's "
                         "language (`pages[].route.language`, with the letter counts in `route.signals`). Arabic "
                         "pages are then read by Nuqta-Arabic-OCR-4B, whose reading becomes the page text; "
                         "PaddleOCR's stays as the second reading, and every place where the two disagree is a "
                         "review item (`value_mismatch` for numbers, dates and IDs, `line_disagreement`, "
                         "`missing_text`, `unsupported_text`, with PaddleOCR's line box) and the page gets an "
                         "`agreement`. English pages keep PaddleOCR's reading; text layers are taken as they are. "
                         "The `questions` are answered by the local text LLM from the document only, with page "
                         "citations checked against the pages. The text is NOT corrected by the LLM unless "
                         "`correct=true`. Poll `GET /v1/jobs/{jobId}` (or use `callbackUrl`). At most "
                         "`ANSWER_MAX_PAGES` pages.")
async def printed_extract_and_answer(
        request: Request, response: Response, file: UploadFile = File(...),
        questions: list[str] | None = Form(None, description="A question about the document; repeat the field for "
                                                             "several (at most ANSWER_MAX_QUESTIONS)"),
        lang: str | None = Form(None, description="auto (default): decide per page; ar / en: read every scanned "
                                                  "page as Arabic (Nuqta) / English (PaddleOCR)"),
        correct: bool = Form(False, description="true: the text LLM also corrects and formats the text (protected "
                                                "values masked). Off by default: LLM correction of OCR text can "
                                                "change correct words"),
        crossCheck: bool = Form(True, description="false: no comparison of Nuqta with PaddleOCR (no crosscheck "
                                                  "review items, no agreement)"),
        callbackUrl: str | None = Form(None, description="Webhook URL (host must be allow-listed)"),
        externalId: str | None = Form(None, description="Your reference, echoed in the job and webhook "
                                                        f"(at most {MAX_EXTERNAL_ID} characters)"),
        metadata: str | None = Form(None, description="JSON object echoed in the job and webhook "
                                                      f"(at most {MAX_METADATA_BYTES} bytes)"),
        includeBoxes: bool | None = Form(None, description="Add PaddleOCR's `lines` [{text, confidence, bbox}] and "
                                                           "the image size to OCR pages"),
        profile: str | None = Form(None, description="Processing profile: one of your client's (default: its first)"),
        idempotency_key: str | None = Header(None, alias="Idempotency-Key",
                                             description="Retry-safe uploads: the same key, file and options return "
                                                         "the same job (within RESULT_TTL_S)"),
        client: Client = Depends(require_scope("documents")), settings: Settings = Depends(app_settings),
        store: JobStore = Depends(app_store), clients: ClientRegistry = Depends(app_clients)):
    if not (settings.answer_enabled and settings.printed_ar_enabled):
        raise ApiError(503, "printed_unavailable", "printed extract-and-answer is disabled on this server")
    prof = use_profile(clients, client, profile)
    if not prof.return_text:
        raise ApiError(403, "forbidden", f"profile {prof.name} returns no text: use POST /v1/documents")
    qs = [q.strip() for q in questions or [] if q and q.strip()]
    if len(qs) > settings.answer_max_questions:
        raise ApiError(422, "invalid_request", f"at most {settings.answer_max_questions} questions")
    if any(len(q) > settings.answer_max_question_chars for q in qs):
        raise ApiError(422, "invalid_request",
                       f"a question must be at most {settings.answer_max_question_chars} characters")
    if (lang or "auto") not in LANGS:
        raise ApiError(422, "invalid_request", "lang must be one of: " + ", ".join(LANGS))
    options = PrintedOptions(qs, "auto", correct, lang or "auto", crossCheck)
    return await queue_job(request, response, file, client, settings, store, prof, callbackUrl, externalId, metadata,
                           includeBoxes, idempotency_key, endpoint="printed-extract-and-answer",
                           task_options={"task": PRINTED_TASK, "answer": options.to_job()},
                           task_facts={"questions": len(qs), "lang": options.lang, "correct": correct,
                                       "crossCheck": crossCheck})


@status_router.get("/health/printed", tags=["experimental"],
                   summary="Experimental: status of the printed Arabic model (Nuqta): enabled, and reachable (openai "
                           "backend) or downloaded / loaded (transformers). Not part of /health or /health/ready")
def printed_health(request: Request) -> dict:
    return request.app.state.printed.status()
