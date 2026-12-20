"""Arbitrator eligibility (experimental): is a document relevant evidence of arbitration cases or experience?

1. Extraction as in printed extract-and-answer (app/printed): text layers as they are, Arabic scanned pages read by
   Nuqta, English ones by PaddleOCR. No cross-check, no LLM correction.
2. One call to the text LLM (the service's LlmClient: same server, statistics and retry rules as extract-and-answer)
   with the pages' text (at most ANSWER_CONTEXT_CHARS).
3. Checks by the service itself, never trusting the model: every evidence quote must be found on its page, and a
   `relevant` decision without one verified quote becomes `insufficient_information`.
4. A confidence computed by the service from that check (`_confidence`), never reported by the model itself.
5. The case number (رقم القضية) and deed number (رقم الصك) the model copied are kept only when found in the text, on a
   page that names a case / deed (`verify_number`); otherwise null.
6. The caller's `name`, if given, is looked for in the text by the service itself (`find_name`), never by the model:
   its words in order, up to NAME_GAP other words between two of them.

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
NO_TEXT_AR = "تعذّرت قراءة أي نص من المستند، لذلك لا يمكن تقييمه."
UNVERIFIED = ("The text model judged the document relevant, but none of the evidence it quoted was found in the "
              "document, so the decision is not used.")
UNVERIFIED_AR = ("رأى النموذج النصي أن المستند ذو صلة، لكن لم يُعثر في المستند على أيٍّ من الاقتباسات التي استشهد بها، "
                 "لذلك لم يُعتمد القرار.")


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
            "reasonAr": str(d.get("reasonAr") or "").strip(),
            "caseNumber": str(d.get("caseNumber") or "").strip(), "deedNumber": str(d.get("deedNumber") or "").strip(),
            "evidence": [e for e in evidence if e["quote"]][:prompts.MAX_EVIDENCE]}


def _page_keys(pages: list[dict]) -> dict[int, list[str]]:
    """Every reading of every page in its comparison form (guards.match_key)."""
    return {p["page"]: [guards.match_key(t) for t in ([r["text"] for r in p["readings"] if r.get("text")]
                                                     or [p["text"]]) if t] for p in pages}


_NUMBER = re.compile(r"[0-9](?:[0-9/\-.]*[0-9])?")  # after match_key, digits are Western
# A page names the number's kind: قضية / القضيه / قضايا / الدعوى, Case; صك / الصك, Deed
_LABELS = {"case": re.compile(r"قضي|قضاي|دعوى|دعوي|\bcase\b"), "deed": re.compile(r"صك|\bdeed\b")}


def verify_number(value: str, kind: str, keys: dict[int, list[str]]) -> str | None:
    """The number (Western digits) when it occurs as a whole number in the text of a page that also names its kind
    (case / deed), else None. The model's number is never trusted on its own."""
    found = _NUMBER.findall(guards.match_key(value))
    if len(found) != 1:
        return None  # nothing, or several numbers
    number = found[0]
    whole = re.compile(rf"(?<![0-9]){re.escape(number)}(?![0-9])")
    for texts in keys.values():
        if any(whole.search(t) and _LABELS[kind].search(t) for t in texts):
            return number
    return None


_FILLER = frozenset({"بن", "ابن", "بنت"})  # skipped in the name sent
NAME_GAP = 2  # words the document may have between two words of the name sent (father's, grandfather's name);
# بن / ابن / بنت are not counted
_JOIN = re.compile(r"(?:^|(?<=\s))(عبد|ابو)\s+")  # عبد الله = عبدالله, ابو بكر = ابوبكر


def _name_pattern(name: str) -> re.Pattern | None:
    key = _JOIN.sub(r"\1", guards.match_key(name))
    parts = [w for w in re.findall(r"\w+", key) if w not in _FILLER]
    if not parts:
        return None
    filler = r"(?:(?:بن|ابن|بنت)\W+)?"
    gap = rf"\W+{filler}(?:\w+\W+{filler}){{0,{NAME_GAP}}}"
    return re.compile(r"(?<!\w)" + gap.join(re.escape(w) for w in parts) + r"(?!\w)")


def find_name(name: str, keys: dict[int, list[str]]) -> list[int]:
    """The pages whose text contains the name: its words in order, with at most NAME_GAP other words between two of
    them, بن / ابن / بنت not counted (so a shorter name such as first + family name matches the full one). Arabic
    letter variants, tashkeel, case and spacing ignored, عبد الله = عبدالله. No fuzzy matching: an OCR error in the
    name makes it not found."""
    pattern = _name_pattern(name)
    if pattern is None:
        return []
    return [page for page, texts in keys.items() if any(pattern.search(_JOIN.sub(r"\1", t)) for t in texts)]


def _verify(evidence: list[dict], pages: list[dict]) -> list[dict]:
    texts = {p["page"]: [r["text"] for r in p["readings"] if r.get("text")] or [p["text"]] for p in pages}
    return [{**e, "verified": e["page"] in texts and guards.located(e["quote"], *texts[e["page"]])} for e in evidence]


def decide(pages: list[dict], svc: Services, settings) -> tuple[dict, str | None, list[str], int]:
    """({isRelevant, status, reasonEn, reasonAr, reason, caseNumber, deedNumber, evidence}, the text model if it was
    asked, warnings, LLM ms).
    Raises LlmError when the text model is disabled, unreachable or its reply is unusable."""
    warnings: list[str] = []
    given, truncated = _context(pages, settings.answer_context_chars)
    if truncated:
        warnings.append("context_truncated")
    if not given:
        return {"isRelevant": False, "status": "insufficient_information", "reasonEn": NO_TEXT,
                "reasonAr": NO_TEXT_AR, "reason": NO_TEXT, "caseNumber": None, "deedNumber": None,
                "evidence": []}, None, warnings, 0
    alm = AnswerLlm(svc.llm, settings)
    if not alm.text_available():
        raise LlmError("the text model is disabled (LLM_ENABLED=false)")
    t0 = time.perf_counter()
    got = svc.llm.chat_json(alm.text_model, prompts.RELEVANCE_PROMPT, prompts.relevance_input(given, truncated),
                            prompts.RELEVANCE_SCHEMA, "arbitrator_relevance", settings.answer_timeout_s,
                            settings.answer_max_tokens, _parse)
    ms = round((time.perf_counter() - t0) * 1000)
    evidence = _verify(got["evidence"], pages)
    status, reason, reason_ar = got["decision"], got["reason"], got["reasonAr"]
    if status == "relevant" and not any(e["verified"] for e in evidence):
        status, reason, reason_ar = "insufficient_information", UNVERIFIED, UNVERIFIED_AR
    keys = _page_keys(pages)
    return {"isRelevant": status == "relevant", "status": status, "reasonEn": reason, "reasonAr": reason_ar or None,
            "reason": reason, "caseNumber": verify_number(got["caseNumber"], "case", keys),
            "deedNumber": verify_number(got["deedNumber"], "deed", keys), "evidence": evidence}, \
        alm.text_model, warnings, ms


def assess(data: bytes, filename: str, svc: Services, max_pages: int | None = None,
           profile: Profile | dict | None = None, name: str | None = None) -> dict:
    """The endpoint's result. `name`: look for it in the text (nameFound / namePages; null when not given).
    Raises FileRejected for unusable uploads, PrintedUnavailable when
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
    name_pages = find_name(name, _page_keys(routed.pages)) if name else None
    verdict["nameFound"] = None if name_pages is None else bool(name_pages)
    verdict["namePages"] = name_pages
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
