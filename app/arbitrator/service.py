"""Arbitrator eligibility (experimental): is a document relevant evidence of arbitration cases or experience?

1. Extraction as in printed extract-and-answer (app/printed): text layers as they are, Arabic scanned pages read by
   Nuqta, English ones by PaddleOCR. No cross-check, no LLM correction.
2. One call to the text LLM (the service's LlmClient: same server, statistics and retry rules as extract-and-answer)
   with the pages' text (at most ANSWER_CONTEXT_CHARS).
3. Checks by the service itself, never trusting the model: every evidence quote must be found on its page, and a
   `relevant` decision without one verified quote becomes `insufficient_information`.
4. A confidence computed by the service from that check (`_confidence`), never reported by the model itself.
5. The document number (رقم الدعوى، رقم القضية، رقم المنازعة، رقم الصك) the model copied is kept only when found in
   the text, on a page that names a claim, case, dispute or deed (`verify_number`); otherwise null.
6. The caller's `name` is looked for in the text by the service itself (`find_name`), never by the model: first and
   family name in order, middle names optional both ways (`nameFound`).
7. The model also says which role that person has, with a quote stating it; whom the quote is about (the person
   by name, the addressee of a letter, a list under a heading) is the model's reading. An arbitrator or tribunal
   member is accepted only when the name is in the text and the quote is on its page and about arbitration
   (`isArbitrator`). `isRelevant` needs both:
   a relevant document AND the person as an arbitrator or tribunal member in it. Otherwise the result is
   `not_relevant`, with the service's own reasons and no confidence.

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
NAME_NOT_FOUND = "The document is relevant to arbitration, but the name sent was not found in it."
NAME_NOT_FOUND_AR = "المستند ذو صلة بالتحكيم، لكن الاسم المُرسَل لم يُعثر عليه فيه."
NOT_ARBITRATOR = ("The document is relevant to arbitration, but it does not show the named person as an arbitrator or "
                  "a member of the arbitral tribunal.")
NOT_ARBITRATOR_AR = "المستند ذو صلة بالتحكيم، لكنه لا يُظهر الشخص المذكور محكّمًا أو عضوًا في هيئة التحكيم."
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
    role = d["personRole"]
    if role not in prompts.ROLES:
        raise ValueError("personRole")
    evidence = [{"page": int(e["page"]), "quote": str(e["quote"]).strip()} for e in d.get("evidence") or []]
    return {"decision": decision, "reasonEn": str(d.get("reasonEn") or "").strip(),
            "personRole": role, "personQuote": str(d.get("personQuote") or "").strip(),
            "personPage": int(d.get("personPage") or 0),
            "reasonAr": str(d.get("reasonAr") or "").strip(),
            "documentNumber": str(d.get("documentNumber") or "").strip(),
            "evidence": [e for e in evidence if e["quote"]][:prompts.MAX_EVIDENCE]}


def _page_keys(pages: list[dict]) -> dict[int, list[str]]:
    """Every reading of every page in its comparison form (guards.match_key)."""
    return {p["page"]: [guards.match_key(t) for t in ([r["text"] for r in p["readings"] if r.get("text")]
                                                     or [p["text"]]) if t] for p in pages}


_NUMBER = re.compile(r"[0-9](?:[0-9/\-.]*[0-9])?")  # after match_key, digits are Western
# A page names a claim, case, dispute or deed (after match_key: ة -> ه, ى -> ي): الدعوى / الدعوة, القضية / قضايا,
# المنازعة / النزاع, الصك, and the English words
_LABEL = re.compile(r"دعوي|دعوه|قضي|قضاي|منازع|نزاع|صك|\b(?:case|claim|dispute|deed)s?\b")


def verify_number(value: str, keys: dict[int, list[str]]) -> str | None:
    """The number (Western digits) when it occurs as a whole number in the text of a page that also names a claim,
    case, dispute or deed, else None. The model's number is never trusted on its own."""
    found = _NUMBER.findall(guards.match_key(value))
    if len(found) != 1:
        return None  # nothing, or several numbers
    number = found[0]
    # a whole number: not part of a longer one such as 4512 in 4512/1445
    whole = re.compile(rf"(?<![0-9])(?<![0-9][/\-.]){re.escape(number)}(?![/\-.]?[0-9])")
    for texts in keys.values():
        if any(whole.search(t) and _LABEL.search(t) for t in texts):
            return number
    return None


_FILLER = frozenset({"بن", "ابن", "بنت"})  # never needed to match
# Title words written without a dot at the start of the name sent (after match_key: أ -> ا, ة -> ه). Any short
# abbreviation ending in "." or "/" (م. د/ ا.د. Dr. Capt. ...) is a title too, without being listed (_ABBREV).
_TITLES = frozenset({
    "المهندس", "مهندس", "المهندسه", "مهندسه", "الدكتور", "دكتور", "الدكتوره", "دكتوره", "الاستاذ", "استاذ", "الاستاذه",
    "استاذه", "البروفيسور", "بروفيسور", "المحامي", "محامي", "المحاميه", "محاميه", "الشيخ", "شيخ", "السيد", "سيد",
    "السيده", "سيده", "القاضي", "قاضي", "المستشار", "مستشار", "المستشاره", "معالي", "سعاده", "فضيله", "سمو", "صاحب",
    "اللواء", "لواء", "العميد", "عميد", "العقيد", "عقيد", "المقدم", "الرائد", "النقيب", "الفريق", "المحكم", "محكم",
    "dr", "doctor", "eng", "engineer", "prof", "professor", "mr", "mrs", "ms", "miss", "sir", "sheikh", "shaikh",
    "judge", "counsellor", "counselor", "adv", "advocate", "capt", "captain", "col", "gen", "arbitrator"})
_ABBREV = re.compile(r"^(?:\w{1,4}[./])+")  # م.  د/  ا.د.  dr.  capt.  (also glued: dr.ahmed)
NAME_GAP = 2  # words the document may have between two matched words of the name (بن / ابن / بنت not counted)
_JOIN = re.compile(r"(?:^|(?<=\s))(عبد|ابو)\s+")  # عبد الله = عبدالله, ابو بكر = ابوبكر


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text) if w not in _FILLER]


def name_parts(name: str) -> list[str]:
    """The words of a name in their comparison form, without بن / ابن / بنت and without leading titles: any short
    abbreviation ending in "." or "/", a single letter, or a title word (_TITLES). Only leading words are dropped, so
    a family name such as آل الشيخ stays. A name made of titles only keeps all its words."""
    tokens = _JOIN.sub(r"\1", guards.match_key(name)).split()
    while tokens:
        head = tokens[0]
        if m := _ABBREV.match(head):
            rest = head[m.end():]
            tokens = ([rest] if rest else []) + tokens[1:]
        elif head in _TITLES or len(_words(head)) == 1 and len(_words(head)[0]) == 1 or not _words(head):
            tokens.pop(0)
        else:
            break
    return _words(" ".join(tokens)) or _words(guards.match_key(name))


def _name_pattern(parts: list[str]) -> re.Pattern:
    """First word ... last word in order, any middle word optional, at most NAME_GAP other words between two matched
    ones."""
    filler = r"(?:(?:بن|ابن|بنت)\W+)?"
    gap = rf"\W+{filler}(?:\w+\W+{filler}){{0,{NAME_GAP}}}"
    if len(parts) == 1:
        return re.compile(rf"(?<!\w){re.escape(parts[0])}(?!\w)")
    first, *middle, last = [re.escape(w) for w in parts]
    forward = first + "".join(f"(?:{gap}{m})?" for m in middle) + gap + last
    return re.compile(rf"(?<!\w){forward}(?!\w)")


def _shows(pattern: re.Pattern, parts: list[str], text: str) -> bool:
    """A match whose first word is really a first name: not right after بن / ابن / بنت, nor right after another word
    of the name sent (in عبد الله بن محمد الاحمد and in Omar Khalid Haddad, محمد / Khalid is the father's name)."""
    not_before = _FILLER | set(parts[1:])
    pos = 0
    while m := pattern.search(text, pos):
        before = re.findall(r"\w+", text[max(0, m.start() - 50):m.start()])
        if not before or before[-1] not in not_before:
            return True
        pos = m.start() + 1
    return False


def find_name(name: str, keys: dict[int, list[str]]) -> list[int]:
    """The pages whose text shows the name. Its first and last word (first and family name) must be there, in order;
    the middle words (father's, grandfather's name) may be missing from the document, or the document may have up to
    NAME_GAP other words between two of the name's words, so the full name and a shorter one match each other both
    ways. The first name must not follow بن / ابن / بنت or another word of the name sent (there it is a father's
    name). Leading titles of the name sent (`name_parts`), بن / ابن / بنت, Arabic letter variants and presentation
    forms, tashkeel, case and spacing are ignored; عبد الله = عبدالله. Titles in the document need no handling: the
    name is looked for anywhere in the text. No fuzzy matching: an OCR error in the first or family name makes it not
    found. Nothing here depends on particular names."""
    parts = name_parts(name)
    if not parts:
        return []
    pattern = _name_pattern(parts)
    return [page for page, texts in keys.items() if any(_shows(pattern, parts, _JOIN.sub(r"\1", t)) for t in texts)]


def _verify(evidence: list[dict], pages: list[dict]) -> list[dict]:
    texts = {p["page"]: [r["text"] for r in p["readings"] if r.get("text")] or [p["text"]] for p in pages}
    return [{**e, "verified": e["page"] in texts and guards.located(e["quote"], *texts[e["page"]])} for e in evidence]


# A tribunal role in the person's own line: رئيس / رئيسا / عضو / عضوا, chairman / president / member
_TRIBUNAL_ROLE = re.compile(r"رئيس|عضو|\b(?:chair\w*|president|member)\b")
ROLE_CONTEXT = 300  # characters before the quote on its page where the arbitration heading may be


def _arbitration_context(quote: str, texts: list[str]) -> bool:
    """The quote's line names a tribunal role (رئيسا / عضوا ...) and an arbitration word comes just before it on the
    page, as in a list of the tribunal under a heading (غرفة التحكيم / أ. سامي إبراهيم (رئيساً)). The whole line counts,
    so a quote of the name alone works too."""
    q = guards.match_key(quote)
    for t in texts:
        lines = [guards.match_key(line) for line in t.splitlines()]
        for i, line in enumerate(lines):
            if q in line:
                before = " ".join(lines[:i])[-ROLE_CONTEXT:]
                if _TRIBUNAL_ROLE.search(line) and mentions_arbitration(before + " " + line):
                    return True
        k = " ".join(lines)  # a quote over several lines
        i = k.find(q)
        if i >= 0 and _TRIBUNAL_ROLE.search(q) and mentions_arbitration(k[max(0, i - ROLE_CONTEXT):i]):
            return True
    return False


def person_is_arbitrator(got: dict, pages: list[dict]) -> bool:
    """The model's arbitrator / tribunal_member role, checked here: its role quote must be on its page and be about
    arbitration: an arbitration word in the quote (`mentions_arbitration`), or a tribunal role word in its line with
    an arbitration word just before it (`_arbitration_context`). The quote need not contain the name: a letter says
    "تم تعيينكم محكماً" to its addressee, a list gives the role under a heading. Whom it is about is the model's
    reading; the name itself is checked in the text by `find_name` (nameFound), never by the model."""
    quote, page = got["personQuote"], got["personPage"]
    if got["personRole"] not in prompts.ARBITRATOR_ROLES or not quote:
        return False
    on_page = [p for p in pages if p["page"] == page]
    if not on_page or not _verify([{"page": page, "quote": quote}], on_page)[0]["verified"]:
        return False
    texts = [r["text"] for r in on_page[0]["readings"] if r.get("text")] or [on_page[0]["text"]]
    return mentions_arbitration(quote) or _arbitration_context(quote, texts)


def decide(pages: list[dict], svc: Services, settings, name: str) -> tuple[dict, str | None, list[str], int, bool]:
    """({isRelevant, status, reasonEn, reasonAr, documentNumber, nameFound, isArbitrator, evidence}, the text model if
    it was asked, warnings, LLM ms, whether the person check turned a relevant document into not_relevant).
    Raises LlmError when the text model is disabled, unreachable or its reply is unusable."""
    warnings: list[str] = []
    given, truncated = _context(pages, settings.answer_context_chars)
    if truncated:
        warnings.append("context_truncated")
    if not given:
        return {"isRelevant": False, "status": "insufficient_information", "reasonEn": NO_TEXT,
                "reasonAr": NO_TEXT_AR, "documentNumber": None, "nameFound": False, "isArbitrator": None,
                "evidence": []}, None, warnings, 0, False
    alm = AnswerLlm(svc.llm, settings)
    if not alm.text_available():
        raise LlmError("the text model is disabled (LLM_ENABLED=false)")
    t0 = time.perf_counter()
    got = svc.llm.chat_json(alm.text_model, prompts.RELEVANCE_PROMPT, prompts.relevance_input(given, truncated, name),
                            prompts.RELEVANCE_SCHEMA, "arbitrator_relevance", settings.answer_timeout_s,
                            settings.answer_max_tokens, _parse)
    ms = round((time.perf_counter() - t0) * 1000)
    evidence = _verify(got["evidence"], pages)
    status, reason, reason_ar = got["decision"], got["reasonEn"], got["reasonAr"]
    if status == "relevant" and not any(e["verified"] for e in evidence):
        status, reason, reason_ar = "insufficient_information", UNVERIFIED, UNVERIFIED_AR
    name_found = bool(find_name(name, _page_keys(pages)))
    is_arbitrator = name_found and person_is_arbitrator(got, pages)
    person_failed = status == "relevant" and not is_arbitrator
    if person_failed:  # the business rule: the document AND the person
        status = "not_relevant"
        reason, reason_ar = (NOT_ARBITRATOR, NOT_ARBITRATOR_AR) if name_found else (NAME_NOT_FOUND, NAME_NOT_FOUND_AR)
    return {"isRelevant": status == "relevant", "status": status, "reasonEn": reason, "reasonAr": reason_ar or None,
            "documentNumber": verify_number(got["documentNumber"], _page_keys(pages)), "nameFound": name_found,
            "isArbitrator": is_arbitrator, "evidence": evidence}, alm.text_model, warnings, ms, person_failed


def assess(data: bytes, filename: str, svc: Services, name: str, max_pages: int | None = None,
           profile: Profile | dict | None = None) -> dict:
    """The endpoint's result for the document and the named person (`decide`).
    Raises FileRejected for unusable uploads, PrintedUnavailable when
    PRINTED_AR_FALLBACK=fail and an Arabic page could not be read by Nuqta, LlmError when the text model fails."""
    t0 = time.perf_counter()
    prof = as_profile(profile)
    settings = prof.settings_for(svc.settings)
    if max_pages is not None:
        limit = max_pages if prof.max_pages is None else min(max_pages, prof.max_pages)
        settings = settings.model_copy(update={"max_pages": limit})
    ex, routed = extract_printed(data, svc, settings, PrintedOptions(lang="auto", correct=False, cross_check=False))
    verdict, model, warnings, llm_ms, person_failed = decide(routed.pages, svc, settings, name)
    if any("printed_ar_unavailable" in p["warnings"] for p in routed.pages):
        warnings.append("printed_ar_unavailable")  # Arabic pages read by PaddleOCR only: less reliable text
    # no confidence when the person check overrode the model's relevant: the formula rates the model's decision
    verdict["confidence"], verdict["confidenceLevel"] = (None, None) if person_failed else \
        confidence(verdict["status"], verdict["evidence"], warnings)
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
