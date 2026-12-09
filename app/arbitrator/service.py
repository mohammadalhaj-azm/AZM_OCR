"""Arbitrator eligibility (experimental): is a document relevant evidence of arbitration cases or experience?

1. Extraction as in printed extract-and-answer (app/printed): text layers as they are, Arabic scanned pages read by
   Nuqta, English ones by PaddleOCR. No cross-check, no LLM correction.
2. One call to the text LLM (the service's LlmClient: same server, statistics and retry rules as extract-and-answer)
   with the pages' text (at most ANSWER_CONTEXT_CHARS).
3. Checks by the service itself, never trusting the model: every evidence quote must be found on its page, and a
   `relevant` decision without one verified quote becomes `insufficient_information`.
4. A confidence computed by the service from that check (`_confidence`), never reported by the model itself.

Holds document text: never log it.
"""

import re
import time

from app.answer import guards
from app.answer.llm import AnswerLlm, LlmError
from app.arbitrator import prompts
from app.pipeline import Extracted, Services, as_profile, provenance
from app.printed import PrintedOptions, extract_printed
from app.profiles import Profile

__all__ = ["assess", "LlmError"]

NO_TEXT = "No text could be read from the document, so it cannot be assessed."
UNVERIFIED = ("The text model judged the document relevant, but none of the evidence it quoted was found in the "
              "document, so the decision is not used.")


def _context(pages: list[dict], max_chars: int) -> tuple[list[tuple[int, str]], bool]:
    """(page number, text) given to the model, and whether some text was left out (same rule as extract-and-answer's
    questions)."""
    given, used = [], 0
    for p in pages:
        text = p["text"]
        if not text.strip():
            continue
        if used + len(text) > max_chars:
            rest = max_chars - used
            if rest > 500 and not given:  # a single huge first page: give its head
                given.append((p["page"], text[:rest]))
            return given, True
        given.append((p["page"], text))
        used += len(text)
    return given, False


# Arbitration terms in a quote (after guards.match_key normalisation): تحكيم in any form, and محكم / المحكم /
# محكمين / محكما ... but not محكمة / المحكمة (court, normalised to محكمه).
_ARB_WORD = re.compile(r"(?:^|\s)(?:[وفبلك]{0,2}(?:ال)?)?محكم(?:ين|ان|ون|ا)?(?=$|[\s\W\d])")


def mentions_arbitration(quote: str) -> bool:
    key = guards.match_key(quote)
    return "تحكيم" in key or "arbitrat" in key or bool(_ARB_WORD.search(key))


def confidence(status: str, evidence: list[dict], warnings: list[str]) -> tuple[float | None, str | None]:
    """(score 0.05-0.95, high / medium / low), computed from the verified evidence and the reading's warnings. None
    for insufficient_information (no decision to be confident about). Appends `evidence_conflict` to `warnings` when
    a not_relevant decision quotes arbitration text the service verified."""
    if status == "insufficient_information":
        return None, None
    arb = sum(1 for e in evidence if e["verified"] and mentions_arbitration(e["quote"]))
    if status == "relevant":
        score = 0.6 + 0.1 * min(arb, 3)
    else:  # not_relevant
        score = 0.7
        if arb:
            score -= 0.4
            warnings.append("evidence_conflict")
    if "printed_ar_unavailable" in warnings:
        score -= 0.2
    if "context_truncated" in warnings:
        score -= 0.1
    if any(not e["verified"] for e in evidence):
        score -= 0.1
    score = round(min(0.95, max(0.05, score)), 2)
    return score, "high" if score >= 0.8 else "medium" if score >= 0.5 else "low"


def _parse(d: dict) -> dict:
    decision = d["decision"]
    if decision not in prompts.DECISIONS:
        raise ValueError("decision")
    evidence = [{"page": int(e["page"]), "quote": str(e["quote"]).strip()} for e in d.get("evidence") or []]
    return {"decision": decision, "reason": str(d.get("reason") or "").strip(),
            "evidence": [e for e in evidence if e["quote"]][:prompts.MAX_EVIDENCE]}


def _verify(evidence: list[dict], pages: list[dict]) -> list[dict]:
    texts = {p["page"]: [r["text"] for r in p["readings"] if r.get("text")] or [p["text"]] for p in pages}
    return [{**e, "verified": e["page"] in texts and guards.located(e["quote"], *texts[e["page"]])} for e in evidence]


def decide(pages: list[dict], svc: Services, settings) -> tuple[dict, str | None, list[str], int]:
    """({isRelevant, status, reason, evidence}, the text model if it was asked, warnings, LLM ms).
    Raises LlmError when the text model is disabled, unreachable or its reply is unusable."""
    warnings: list[str] = []
    given, truncated = _context(pages, settings.answer_context_chars)
    if truncated:
        warnings.append("context_truncated")
    if not given:
        return {"isRelevant": False, "status": "insufficient_information", "reason": NO_TEXT, "evidence": []}, \
            None, warnings, 0
    alm = AnswerLlm(svc.llm, settings)
    if not alm.text_available():
        raise LlmError("the text model is disabled (LLM_ENABLED=false)")
    t0 = time.perf_counter()
    got = svc.llm.chat_json(alm.text_model, prompts.RELEVANCE_PROMPT, prompts.relevance_input(given, truncated),
                            prompts.RELEVANCE_SCHEMA, "arbitrator_relevance", settings.answer_timeout_s,
                            settings.answer_max_tokens, _parse)
    ms = round((time.perf_counter() - t0) * 1000)
    evidence = _verify(got["evidence"], pages)
    status, reason = got["decision"], got["reason"]
    if status == "relevant" and not any(e["verified"] for e in evidence):
        status, reason = "insufficient_information", UNVERIFIED
    return {"isRelevant": status == "relevant", "status": status, "reason": reason, "evidence": evidence}, \
        alm.text_model, warnings, ms


def assess(data: bytes, filename: str, svc: Services, max_pages: int | None = None,
           profile: Profile | dict | None = None) -> dict:
    """The endpoint's result. Raises FileRejected for unusable uploads, PrintedUnavailable when
    PRINTED_AR_FALLBACK=fail and an Arabic page could not be read by Nuqta, LlmError when the text model fails."""
    t0 = time.perf_counter()
    prof = as_profile(profile)
    settings = prof.settings_for(svc.settings)
    if max_pages is not None:
        limit = max_pages if prof.max_pages is None else min(max_pages, prof.max_pages)
        settings = settings.model_copy(update={"max_pages": limit})
    ex, routed = extract_printed(data, svc, settings, PrintedOptions(lang="auto", correct=False, cross_check=False))
    verdict, model, warnings, llm_ms = decide(routed.pages, svc, settings)
    if any("printed_ar_unavailable" in p["warnings"] for p in routed.pages):
        warnings.append("printed_ar_unavailable")  # Arabic pages read by PaddleOCR only: less reliable text
    verdict["confidence"], verdict["confidenceLevel"] = confidence(verdict["status"], verdict["evidence"], warnings)
    processing = provenance(Extracted(filename, ex, False, t0, False, prof, settings, routed), None, None)
    if model:
        processing["llm"] = model
    processing["printed"] = routed.printed
    timings = {**ex.timings_ms, **routed.timings, "llm": llm_ms}
    timings["total"] = round((time.perf_counter() - t0) * 1000)
    result = {**verdict, "file": {"name": filename, "mimeType": ex.mime_type, "pages": len(ex.pages)},
              "timingsMs": timings, "processing": processing}
    if warnings:
        result["warnings"] = warnings
    return result
