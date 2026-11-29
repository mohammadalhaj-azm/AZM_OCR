"""Cross-check of the two readings of an Arabic page: Nuqta (the text we return) and PaddleOCR (an independent
second reader). Pure functions, no I/O.

A document VLM can read a word as a *different real word*, drop a line or repeat one, and it gives no confidence.
PaddleOCR fails differently and says where each line is on the page, but on printed Arabic it is a weak reader: it
glues words ("السندرقماً"), drops or swaps letters ("تلادثمائة رال"), and its English recognizer adds Latin junk to
Arabic boxes ("il", "algal"). Measured on a real page (a Nafith promissory note, 2026-11-29), a word-by-word comparison
flagged 24 places, every one a PaddleOCR error. So the check only reports what PaddleOCR can tell reliably:

    value_mismatch     a run of digits (amount, date, ID number) in one reading that the other reading has nowhere
    line_disagreement  a confident PaddleOCR line whose letters are largely not at that place in Nuqta's reading
    missing_text       a confident PaddleOCR line with no counterpart anywhere in Nuqta's reading: Nuqta may have
                       dropped it
    unsupported_text   words Nuqta read where PaddleOCR's reading has nothing similar: Nuqta may have invented them
                       (not when PaddleOCR confirms the same words elsewhere on the page, e.g. a repeated name)

What it does NOT catch: a single word or letter swapped inside a longer line (one-letter differences are exactly what
PaddleOCR gets wrong all the time on Arabic, so they can't be told apart from its own errors), and letters inside IDs
(only their digits are compared). Lines PaddleOCR itself is unsure of (below ROUTING_LOW_LINE_CONF) are not used.

Comparisons ignore tashkeel, alef/yeh/ta-marbuta forms, digit shapes, case, spaces, punctuation and Markdown/HTML
markup, and text read in another order (e.g. table columns); the text itself is never changed. `agreement` is a
character-level similarity of the two readings (raw and normalized), NOT accuracy. Thresholds are STARTING VALUES.

Measured on that page with planted errors in Nuqta's real reading (2026-11-29): 3 false flags, and 9 of 10 errors
caught (changed / dropped ID digit, changed amount and date, one word of the creditor's name, a dropped and an
invented sentence, swapped words); missed: the creditor's whole name replaced by another (the same name elsewhere on
the page confirmed its words). Stricter settings caught 10/10 with 10+ false flags; laxer ones had 0 false flags and
missed 3-4. One page only: not a calibration.
"""

import difflib
import re

from app.answer import guards
from app.config import Settings
from app.ocr.merge import count_arabic
from app.schemas import OcrLine

_WORD = re.compile(r"\w+")
_DIGIT_RUN = re.compile(r"[0-9]+")  # match_key has already turned ٠-٩ / ۰-۹ into 0-9
_ARABIC_OR_DIGIT = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿0-9]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
_SPACE = re.compile(r"\s+")
MIN_MOVED_BLOCK = 2  # words: text that moved counts only in blocks (a single word is found anywhere by chance)
_BLOCK = 3  # letters: shorter common pieces ("ال", "ات") are everywhere in Arabic and prove nothing
_WINDOW = 3  # tokens around the aligned part, where a line / a run is looked for in the other reading
_UNSUPPORTED_MAX_COVER = 0.5  # a Nuqta run is unsupported when less than this share of its letters is nearby
_MISSING_MAX_COVER = 0.5  # a PaddleOCR line is missing when less than this share of it is anywhere in Nuqta's text
MIN_CHARS = 3  # shorter lines / runs are not checked (single letters, page numbers)


def _words(text: str) -> list[str]:
    return guards.strip_markup(text).split()


def _tokens(words: list[str]) -> list[tuple[str, int]]:
    """(comparison key, index of the word it comes from); one word can give several tokens (e.g. "12/05")."""
    return [(k, i) for i, w in enumerate(words) for k in _WORD.findall(guards.match_key(w))]


def _cover(part: str, text: str, min_block: int | None = None) -> float:
    """Share of `part`'s characters found, in order, in `text` (blocks of at least min_block characters)."""
    if not part:
        return 1.0
    min_block = min_block or _BLOCK
    sm = difflib.SequenceMatcher(None, part, text, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks() if b.size >= min_block) / len(part)


def _cover_tokens(tokens: list[str], text: str, min_block: int | None = None) -> float:
    """`_cover` token by token: the order of the parts of a line doesn't matter (engines order numbers and Arabic
    words of one line differently), glued or split words still match (`text` has no spaces)."""
    total = sum(len(t) for t in tokens)
    if not total:
        return 1.0
    return sum(_cover(t, text, min_block) * len(t) for t in tokens) / total


def _ratio(a: str, b: str) -> float | None:
    if not a and not b:
        return None
    return round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 4)


def _item(page: int, reason: str, category: str, quote: str | None = None, suggestion: str | None = None,
          located: bool | None = None, confidence: float | None = None, bbox: list[float] | None = None) -> dict:
    item = {"page": page, "quote": quote, "suggestion": suggestion, "reason": reason, "category": category,
            "source": "crosscheck", "located": located, "confidence": confidence}
    if bbox is not None:  # only on items about a PaddleOCR line (the API leaves the field out otherwise)
        item["bbox"] = bbox
    return item


# --- values ----------------------------------------------------------------------------------------------------------

def _runs(text: str) -> list[str]:
    return _DIGIT_RUN.findall(guards.match_key(text))


def _unseen(value: str, other_runs: list[str]) -> bool:
    """A digit run of the value that is not part of any digit run of the other reading. Runs are compared one by one,
    so separators, digit shapes and the order of a date's parts don't matter, and junk letters next to digits
    ("g1448") are ignored; a different digit, a missing digit or a missing number is reported (from one side or the
    other: "1250" vs "1280", "207457995" vs "2074579950")."""
    return any(not any(r in o for o in other_runs) for r in _runs(value))


def value_items(page: int, nuqta: str, lines: list[OcrLine], s: Settings) -> list[dict]:
    """Protected values (app/answer/guards.py PROTECTED) with digits the other reading doesn't have."""
    paddle_runs = [r for ln in lines for r in _runs(ln.text)]
    nuqta_runs = _runs(nuqta)
    out, seen = [], set()
    for m in guards.PROTECTED.finditer(nuqta):
        key = "".join(_runs(m.group(0)))
        if key and key not in seen and _unseen(m.group(0), paddle_runs):
            seen.add(key)
            out.append(_item(page, "Nuqta read this value, but PaddleOCR read no such digits on the page: check it "
                                   "on the scan", "value_mismatch", quote=m.group(0), located=True))
    for ln in lines:
        if ln.confidence < s.routing_low_line_conf:
            continue  # PaddleOCR itself is unsure of this line
        for m in guards.PROTECTED.finditer(ln.text):
            key = "".join(_runs(m.group(0)))
            if key and key not in seen and _unseen(m.group(0), nuqta_runs):
                seen.add(key)
                out.append(_item(page, f"PaddleOCR read the value {m.group(0)} on this line (confidence "
                                       f"{ln.confidence:.2f}), but Nuqta's reading has no such digits: check it on "
                                       "the scan", "value_mismatch", quote=m.group(0), located=False,
                                 suggestion=m.group(0), confidence=ln.confidence, bbox=list(ln.bbox)))
    return out


def text_layer_value_items(page: int, text: str, reader: str, layer: str) -> list[dict]:
    """Values whose digits the page text (read by `reader`) and the PDF's own text layer don't share. Text layers
    usually have exact digits even when their Arabic word order is broken."""
    text_runs, layer_runs = _runs(text), _runs(layer)
    out, seen = [], set()
    for m in guards.PROTECTED.finditer(layer):
        key = "".join(_runs(m.group(0)))
        if key and key not in seen and _unseen(m.group(0), text_runs):
            seen.add(key)
            out.append(_item(page, f"The PDF's own text layer has the value {m.group(0)}, but {reader}'s reading "
                                   "has no such digits: check it on the scan", "value_mismatch", quote=m.group(0),
                             located=False, suggestion=m.group(0)))
    for m in guards.PROTECTED.finditer(text):
        key = "".join(_runs(m.group(0)))
        if key and key not in seen and _unseen(m.group(0), layer_runs):
            seen.add(key)
            out.append(_item(page, f"{reader} read this value, but the PDF's own text layer has no such digits: "
                                   "check it on the scan", "value_mismatch", quote=m.group(0), located=True))
    return out


# --- text ------------------------------------------------------------------------------------------------------------

def _align(ak: list[str], bk: list[str]) -> tuple[dict[int, int], float | None]:
    """Word alignment: {PaddleOCR token -> Nuqta token} (in order, then text that moved), and the in-order ratio."""
    sm = difflib.SequenceMatcher(None, ak, bk, autojunk=False)
    b_to_a: dict[int, int] = {}
    for blk in sm.get_matching_blocks():
        for x in range(blk.size):
            b_to_a[blk.b + x] = blk.a + x
    ratio = round(sm.ratio(), 4) if ak or bk else None
    for _ in range(3):  # text read in another order (table columns, side notes): blocks of the remaining words
        used_a = set(b_to_a.values())
        ia = [i for i in range(len(ak)) if i not in used_a]
        ib = [j for j in range(len(bk)) if j not in b_to_a]
        if not ia or not ib:
            break
        sm2 = difflib.SequenceMatcher(None, [ak[i] for i in ia], [bk[j] for j in ib], autojunk=False)
        found = False
        for blk in sm2.get_matching_blocks():
            if blk.size < MIN_MOVED_BLOCK:
                continue
            for x in range(blk.size):
                b_to_a[ib[blk.b + x]] = ia[blk.a + x]
            found = True
        if not found:
            break
    return b_to_a, ratio


def crosscheck(page: int, nuqta: str, lines: list[OcrLine], s: Settings) -> tuple[list[dict], dict]:
    """(review items, agreement) for one Arabic page. `lines`: PaddleOCR's lines of the page (reading order)."""
    n_words = _words(nuqta)
    a = _tokens(n_words)
    ak = [k for k, _ in a]
    nuqta_keys = set(ak)
    b: list[tuple[str, int]] = []  # PaddleOCR tokens, Latin junk on Arabic lines left out
    for li, ln in enumerate(lines):
        arabic_line = count_arabic(ln.text) >= len(_LATIN_LETTER.findall(ln.text))  # letters only, not digits
        for k, _ in _tokens(ln.text.split()):
            if arabic_line and not _ARABIC_OR_DIGIT.search(k) and k not in nuqta_keys:
                continue  # the English recognizer's guess on an Arabic box ("il", "algal", "ξuby")
            b.append((k, li))
    bk = [k for k, _ in b]
    b_to_a, _ = _align(ak, bk)
    a_to_b = {i: j for j, i in b_to_a.items()}
    nuqta_all = "".join(ak)

    items = value_items(page, nuqta, lines, s)
    line_items: list[dict] = []
    covered_a: set[int] = set()  # Nuqta tokens already shown as the quote of a line item
    confirmed_a = set(a_to_b)  # Nuqta tokens PaddleOCR supports: matched words, and the span of lines that passed
    for li, ln in enumerate(lines):
        idx = [j for j, (_, l2) in enumerate(b) if l2 == li]
        toks = [bk[j] for j in idx]
        if sum(map(len, toks)) < MIN_CHARS or ln.confidence < s.routing_low_line_conf:
            continue  # too short to judge, or PaddleOCR itself is unsure of this line
        matched = sorted(b_to_a[j] for j in idx if j in b_to_a)
        if matched:
            lo, hi = max(0, matched[0] - _WINDOW), min(len(ak), matched[-1] + _WINDOW + 1)
            cover = _cover_tokens(toks, "".join(ak[lo:hi]))
        else:
            cover = _cover_tokens(toks, nuqta_all, min_block=_BLOCK + 1)  # anywhere on the page: longer pieces
        if cover >= s.printed_line_agree_min:
            if matched:
                confirmed_a.update(range(matched[0], matched[-1] + 1))
            continue
        if not matched and cover < _MISSING_MAX_COVER:
            line_items.append(_item(page, f"PaddleOCR read this line (confidence {ln.confidence:.2f}), but Nuqta's "
                                          "reading has nothing like it: Nuqta may have left it out. Check it on the "
                                          "scan", "missing_text", suggestion=ln.text, confidence=ln.confidence,
                                    bbox=list(ln.bbox)))
            continue
        span = range(matched[0], matched[-1] + 1) if matched else range(0)
        covered_a.update(span)
        quote = " ".join(n_words[w] for w in sorted({a[i][1] for i in span})) or None
        line_items.append(_item(page, f"Nuqta and PaddleOCR read this line differently (only {cover:.0%} of "
                                      f"PaddleOCR's letters are at this place in Nuqta's reading; PaddleOCR confidence "
                                      f"{ln.confidence:.2f}). `quote` is Nuqta's reading, `suggestion` PaddleOCR's: "
                                      "check it on the scan", "line_disagreement", quote=quote, suggestion=ln.text,
                                located=True if quote else None, confidence=ln.confidence, bbox=list(ln.bbox)))
    items += line_items

    # Nuqta words with nothing similar at that place in PaddleOCR's reading
    i = 0
    while i < len(a):
        if i in a_to_b or i in covered_a:
            i += 1
            continue
        start = i
        while i < len(a) and i not in a_to_b and i not in covered_a:
            i += 1
        run = ak[start:i]
        if sum(map(len, run)) < MIN_CHARS:
            continue
        if all(any(ak[x] == t and x in confirmed_a for x in range(len(a))) for t in run):
            continue  # every word is confirmed by PaddleOCR elsewhere on the page (e.g. a name repeated in a clause)
        before = [a_to_b[x] for x in range(start - 1, -1, -1) if x in a_to_b][:1]
        after = [a_to_b[x] for x in range(i, len(a)) if x in a_to_b][:1]
        if before or after:
            lo = max(0, min(before + after) - _WINDOW)
            hi = min(len(bk), max(before + after) + _WINDOW + 1)
            cover = _cover_tokens(run, "".join(bk[lo:hi]))
        else:
            cover = _cover_tokens(run, "".join(bk), min_block=_BLOCK + 1)
        if cover < _UNSUPPORTED_MAX_COVER:
            words = sorted({a[x][1] for x in range(start, i)})
            items.append(_item(page, "Nuqta read this, but PaddleOCR's reading has nothing similar at this place: "
                                     "it may be invented (or PaddleOCR missed it). Check it on the scan",
                               "unsupported_text", quote=" ".join(n_words[w] for w in words), located=True))

    if len(items) > s.printed_max_review_items:
        rest = len(items) - s.printed_max_review_items
        items = items[:s.printed_max_review_items]
        items.append(_item(page, f"{rest} more disagreements between Nuqta and PaddleOCR on this page are not "
                                 "listed: review the whole page", "line_disagreement"))
    raw_n = _SPACE.sub("", guards.strip_markup(nuqta))
    raw_p = _SPACE.sub("", "".join(ln.text for ln in lines))
    agreement = {
        "raw": _ratio(raw_n, raw_p),
        "normalized": _ratio(nuqta_all, "".join(bk)),
        "paddleWordsFound": round(len(b_to_a) / len(b), 4) if b else None,
        "nuqtaWordsSupported": round(len(a_to_b) / len(a), 4) if a else None,
    }
    return items, agreement
