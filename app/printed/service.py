"""Printed AR/EN extract-and-answer, stage 1: route each page by language, read Arabic pages with Nuqta, cross-check.

Same two stages as extract-and-answer (app/answer/service.py), and the same stage 2 (`finish`: optional correction,
then the questions answered from the document with verified citations). Only stage 1 differs:

1. `extract` as for /v1/documents: text layers taken as they are, scanned pages and images OCR'd by PaddleOCR.
2. Per scanned page, the language of PaddleOCR's reading (app/printed/routing.py): Arabic pages go to Nuqta, sent
   from the OCR thread as soon as PaddleOCR is done with the page, so Nuqta reads earlier pages while PaddleOCR
   works on later ones (and vLLM batches the pages that arrive together). English pages keep PaddleOCR's reading.
3. Arabic pages: Nuqta's reading is the page text; PaddleOCR's is kept as the second reading and every disagreement
   is a review item (app/printed/crosscheck.py). Nuqta's text is returned as the model wrote it (line endings only).

Holds document text: never log it.
"""

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from app.answer.routing import PADDLE, TEXT_LAYER, ocr_signals
from app.answer.service import AnswerOptions, Routed, _read, _text_layer_page
from app.config import ConfigError, Settings
from app.extractors import extract
from app.handwriting.guards import is_blank, repetition_loop
from app.handwriting.service import tidy
from app.normalize import clean_text, detect_languages
from app.printed.backends import PrintedBackend, PrintedUnavailable, make_backend, prepare
from app.printed.crosscheck import crosscheck, text_layer_value_items
from app.printed.routing import NUQTA, LangOverride, decide_language, language_signals
from app.schemas import ExtractionResult

log = logging.getLogger(__name__)
PRINTED_TASK = "printed_extract_and_answer"
LANGS = ("auto", "ar", "en")
WARNING_TEXT = {"truncated": "Nuqta's output was cut off (PRINTED_AR_MAX_NEW_TOKENS): text may be missing",
                "repetition_loop": "Nuqta repeated itself: part of this text may be invented"}


def config_problems(s: Settings) -> list[str]:
    problems = []
    if s.printed_ar_backend == "openai" and not s.printed_ar_base_url:
        problems.append("PRINTED_AR_BACKEND=openai needs PRINTED_AR_BASE_URL")
    for name in ("printed_ar_max_pixels", "printed_ar_max_new_tokens", "printed_ar_concurrency",
                 "printed_ar_timeout_s", "printed_max_review_items"):
        if getattr(s, name) <= 0:
            problems.append(f"{name.upper()} must be positive")
    for name in ("printed_ar_min_share", "printed_line_agree_min"):
        if not 0 <= getattr(s, name) <= 1:
            problems.append(f"{name.upper()} must be in [0, 1]")
    if s.printed_ar_min_letters < 1:
        problems.append("PRINTED_AR_MIN_LETTERS must be at least 1")
    return problems


class PrintedService:
    """The Nuqta model (one instance per process) and its guards."""

    def __init__(self, settings: Settings, backend: PrintedBackend | None = None):
        self.s = settings
        self.enabled = settings.printed_ar_enabled
        if self.enabled and (problems := config_problems(settings)):
            raise ConfigError("printed Arabic configuration is invalid: " + "; ".join(problems))
        self.backend = backend or (make_backend(settings) if self.enabled else None)

    @property
    def concurrency(self) -> int:
        return self.s.printed_ar_concurrency if getattr(self.backend, "name", "") == "openai" else 1

    def close(self) -> None:
        close = getattr(self.backend, "close", None)
        if close:
            close()

    def warmup(self) -> None:
        try:
            self.backend.load()
        except PrintedUnavailable as e:
            log.warning("printed warmup failed: %s", e)

    def status(self) -> dict:
        if not self.enabled:
            return {"enabled": False}
        return {"enabled": True, "model": self.s.printed_ar_model, "revision": self.s.printed_ar_revision or None,
                **self.backend.status()}

    def model_info(self) -> dict:
        return self.backend.info() if self.backend is not None else {}

    def read(self, img_bgr: np.ndarray) -> dict:
        """One page image (BGR, already `prepare`d): {text, ms, warnings}. Raises PrintedUnavailable."""
        if not self.enabled or self.backend is None:
            raise PrintedUnavailable("printed Arabic OCR is disabled (PRINTED_AR_ENABLED=false)")
        out = self.backend.transcribe(img_bgr)
        text = tidy(out.text)
        warnings = []
        if out.finish_reason == "length":
            warnings.append("truncated")
        if repetition_loop(text):
            warnings.append("repetition_loop")
        return {"text": text, "ms": out.ms, "warnings": warnings}


@dataclass
class PrintedOptions(AnswerOptions):
    """The job options of POST /v1/printed/extract-and-answer (stored with the job)."""
    lang: LangOverride = "auto"
    cross_check: bool = True

    @classmethod
    def of(cls, value: "PrintedOptions | dict | None") -> "PrintedOptions":
        if isinstance(value, PrintedOptions):
            return value
        d = value or {}
        return cls(list(d.get("questions") or []), "auto", bool(d.get("correct", False)), d.get("lang") or "auto",
                   bool(d.get("crossCheck", True)))

    def to_job(self) -> dict:
        return {"questions": self.questions, "correct": self.correct, "lang": self.lang, "crossCheck": self.cross_check}


def _submit(pool: ThreadPoolExecutor | None, printed: PrintedService | None, img: np.ndarray) -> Future | None:
    if pool is None or printed is None:
        return None
    return pool.submit(printed.read, img)


def make_inspector(s: Settings, opts: PrintedOptions, pool: ThreadPoolExecutor | None,
                   printed: PrintedService | None):
    """Runs on the OCR thread for every scanned page: language decision, and Arabic pages are handed to Nuqta at
    once (the future is kept on the page)."""
    def inspect(img: np.ndarray, out) -> dict:
        blank = out.detected == 0 and is_blank(img, s.handwriting_blank_ink_ratio)
        sig = {**ocr_signals(out, None, s), **language_signals(out.text)}
        lang, reason = decide_language(sig, s, opts.lang, out.detected, blank)
        future = None
        if lang == "ar":
            future = _submit(pool, printed, prepare(img, s.printed_ar_max_pixels))
        return {"signals": sig, "language": lang, "reason": reason, "future": future,
                "inked": out.detected == 0 and not blank}
    return inspect


def text_layer_rule(s: Settings, opts: PrintedOptions):
    """Which PDF text layers are used as they are (None = all). Arabic ones are read from the rendered page instead:
    their word order and ligatures are often broken, which no check of the text alone reliably detects."""
    if s.printed_text_layer == "keep" or (opts.lang == "en" and s.printed_text_layer == "ocr_arabic"):
        return None
    if s.printed_text_layer == "ocr_all" or opts.lang == "ar":
        return lambda text: False

    def keep(text: str) -> bool:
        return decide_language(language_signals(text), s)[0] != "ar"
    return keep


def extract_printed(data: bytes, svc, settings: Settings, options: PrintedOptions | dict | None) -> tuple[
        ExtractionResult, Routed]:
    """Raises FileRejected for unusable uploads, PrintedUnavailable when PRINTED_AR_FALLBACK=fail and an Arabic page
    could not be read by Nuqta."""
    opts = PrintedOptions.of(options)
    s = settings
    printed = getattr(svc, "printed", None)
    usable = printed is not None and printed.enabled
    pool = ThreadPoolExecutor(max_workers=printed.concurrency, thread_name_prefix="nuqta") if usable else None
    try:
        ex = extract(data, s, svc.engine, inspect=make_inspector(s, opts, pool, printed if usable else None),
                     keep_text_layer=text_layer_rule(s, opts))
        t0 = time.perf_counter()
        routed = Routed(opts, [], {})
        nuqta_pages, nuqta_ms = 0, 0
        for p in ex.pages:
            if p.method == "text_layer":
                page = _text_layer_page(p)
                langs = detect_languages(p.text)
                page["route"].update(language=langs[0] if langs else None, decidedBy=TEXT_LAYER)
                routed.pages.append(page)
                continue
            page, ms = _page(p, s, opts, usable)
            if ms is not None:
                nuqta_pages += 1
                nuqta_ms += ms
            routed.pages.append(page)
        wait_ms = round((time.perf_counter() - t0) * 1000)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    routed.timings = {"nuqta": nuqta_ms, "nuqtaPages": nuqta_pages, "nuqtaWait": wait_ms}
    info = printed.model_info() if usable else {}
    routed.printed = {
        "backend": info.get("backend"), "name": info.get("name") or s.printed_ar_model,
        "revision": info.get("revision"), "servedName": info.get("servedName"), "device": info.get("device"),
        "used": nuqta_pages > 0, "promptMode": s.printed_ar_prompt_mode, "maxPixels": s.printed_ar_max_pixels,
        "minLetters": s.printed_ar_min_letters, "minShare": s.printed_ar_min_share,
        "crossCheck": opts.cross_check and s.printed_crosscheck, "lineAgreeMin": s.printed_line_agree_min,
        "fallback": s.printed_ar_fallback, "textLayer": s.printed_text_layer,
    }
    return ex, routed


def _route(insp: dict, engines: list[str], uncertain: bool, reasons: list[str]) -> dict:
    lang = insp["language"]
    return {"kind": "no_text" if lang == "no_text" else "printed", "decidedBy": "language", "uncertain": uncertain,
            "engines": engines, "signals": insp["signals"], "reasons": reasons,
            "language": None if lang == "no_text" else lang}


def _page(p, s: Settings, opts: PrintedOptions, usable: bool) -> tuple[dict, int | None]:
    """(page record, Nuqta's ms when it read the page)."""
    page, ms = _read_page(p, s, opts, usable)
    if p.text_layer is not None:
        _add_text_layer(page, p.text_layer, s, opts)
    return page, ms


def _add_text_layer(page: dict, layer: str, s: Settings, opts: PrintedOptions) -> None:
    """A PDF page that was rendered although it has a text layer: keep that layer as a third reading, and check the
    page text's numbers, dates and IDs against it (text layers usually have exact digits, even when their Arabic word
    order is broken)."""
    layer = clean_text(layer, fix_reversed=True)
    page["readings"].append({"engine": TEXT_LAYER, "text": layer, "confidence": None, "warnings": []})
    page["route"]["engines"].append(TEXT_LAYER)
    page["route"]["reasons"].append("the PDF's text layer was not used as the text (Arabic text layers often store "
                                    "words out of order or split): the page was rendered and read, and the text "
                                    "layer is kept as a reading to check values against")
    if opts.cross_check and s.printed_crosscheck:
        reader = "Nuqta" if page["engine"] == NUQTA else "PaddleOCR"
        page["review"] = text_layer_value_items(page["page"], page["text"], reader, layer) + page["review"]


def _read_page(p, s: Settings, opts: PrintedOptions, usable: bool) -> tuple[dict, int | None]:
    n = p.page
    insp = p.inspection or {"signals": None, "language": "en", "reason": "no OCR signals", "future": None,
                            "inked": False}
    reasons = [insp["reason"]]
    if insp["language"] != "ar":
        page, _ = _read(p, _route(insp, [PADDLE], False, reasons), None, s, None)
        if insp["language"] == "no_text" and insp["inked"]:  # never "empty" silently
            page["route"]["uncertain"] = True
            page["route"]["reasons"].append("the page has ink: a stamp, signature, picture or text PaddleOCR could "
                                            "not find")
            page["review"].append(_review(n, "PaddleOCR found no text on this page, but it is not blank: check "
                                             "the page (or send it again with lang=ar)", "routing", "routing"))
        return page, None

    out, problem = None, None
    if not usable or insp["future"] is None:
        problem = "printed Arabic OCR is disabled on this server"
    else:
        try:
            out = insp["future"].result()
        except PrintedUnavailable as e:  # its message never contains document content
            problem = str(e)
    if problem is not None:
        if s.printed_ar_fallback == "fail":
            raise PrintedUnavailable(problem)
        page, _ = _read(p, _route(insp, [PADDLE], False, reasons), None, s, None)
        page["warnings"].append("printed_ar_unavailable")
        page["review"].insert(0, _review(n, f"{problem}; this Arabic page was read by PaddleOCR only, which reads "
                                            "Arabic less accurately", "unavailable", "printed"))
        return page, None

    review = [_review(n, WARNING_TEXT[w], "model_warning", "printed") for w in out["warnings"]]
    agreement = None
    paddle_lines = p.lines or []
    if opts.cross_check and s.printed_crosscheck:
        if p.text.strip():
            items, agreement = crosscheck(n, out["text"], paddle_lines, s)
            review += items
        else:
            review.append(_review(n, "PaddleOCR read nothing on this page, so Nuqta's reading could not be checked",
                                  "inconsistent", "crosscheck"))
    confident = [ln.text for ln in paddle_lines if ln.confidence >= s.routing_low_line_conf]
    readings = [{"engine": NUQTA, "text": out["text"], "confidence": None, "warnings": out["warnings"]},
                {"engine": PADDLE, "text": p.text, "confidence": p.confidence, "warnings": []}]
    page = {"page": n, "method": p.method, "engine": NUQTA, "route": _route(insp, [NUQTA, PADDLE], False, reasons),
            "text": out["text"], "confidence": None, "readings": readings, "warnings": [], "review": review,
            "agreement": agreement, "lines": p.lines, "width": p.width, "height": p.height,
            "_marked": out["text"], "_reference": "\n".join(confident) or None}
    return page, out["ms"]


def _review(page: int, reason: str, category: str, source: str) -> dict:
    return {"page": page, "quote": None, "suggestion": None, "reason": reason, "category": category,
            "source": source, "located": None, "confidence": None}
