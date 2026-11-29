"""Cross-check of the two readings of an Arabic page: Nuqta (the text we return) and PaddleOCR (an independent
second reader). Pure functions, no I/O.

A document VLM can read a word as a *different real word*, drop a line or repeat one, and it gives no confidence.
PaddleOCR reads Arabic less well, but it fails differently, and it says where each line is on the page. So every
place where the two readings disagree becomes a review item for a person, with PaddleOCR's line box:

    value_mismatch     a number, date, amount or ID that only one of the two read (the most important ones)
    line_disagreement  a PaddleOCR line that Nuqta's reading matches only in part (below PRINTED_LINE_AGREE_MIN)
    missing_text       a PaddleOCR line with no counterpart in Nuqta's reading: Nuqta may have dropped it
    unsupported_text   words Nuqta read that PaddleOCR's reading has nothing for: Nuqta may have invented them

The comparison ignores what OCR engines legitimately differ in (tashkeel, alef/yeh/ta-marbuta forms, digit shapes,
case, punctuation, Markdown/HTML markup, and the order of blocks such as table columns); the text itself is never
changed. Agreement is reported twice, on the raw words and on the normalized ones, so normalization can't hide
differences. These are word-level similarities of two readings, NOT accuracy: two readers can agree and both be
wrong. The threshold is a STARTING VALUE, NOT CALIBRATED.
"""

import difflib
import re

from app.answer import guards
from app.config import Settings
from app.schemas import OcrLine

_TAG = re.compile(r"<[^<>]{1,200}>")  # HTML tables in markdown mode
_WORD = re.compile(r"\w+")
_SEP = re.compile(r"[\s.,:/\-٫٬]+")  # inside numbers, dates and IDs
MIN_MOVED_BLOCK = 2  # words; a single moved word counts only if it is at least _MIN_MOVED_CHARS long
_MIN_MOVED_CHARS = 4


def _words(text: str) -> list[str]:
    return _TAG.sub(" ", text).split()


def _tokens(words: list[str]) -> list[tuple[str, int]]:
    """(comparison key, index of the word it comes from); one word can give several tokens (e.g. "12/05")."""
    return [(k, i) for i, w in enumerate(words) for k in _WORD.findall(guards.match_key(w))]


def _match_remaining(ak: list[str], bk: list[str], a_ok: list[bool], b_ok: list[bool], passes: int = 3) -> None:
    """Text that moved (table columns, side notes read in another order): blocks of the still unmatched words that
    occur on both sides."""
    for _ in range(passes):
        ia = [i for i, ok in enumerate(a_ok) if not ok]
        ib = [j for j, ok in enumerate(b_ok) if not ok]
        if not ia or not ib:
            return
        sm = difflib.SequenceMatcher(None, [ak[i] for i in ia], [bk[j] for j in ib], autojunk=False)
        found = False
        for blk in sm.get_matching_blocks():
            if blk.size == 0:
                continue
            if blk.size < MIN_MOVED_BLOCK and len(ak[ia[blk.a]]) < _MIN_MOVED_CHARS and not ak[ia[blk.a]].isdigit():
                continue
            for x in range(blk.size):
                a_ok[ia[blk.a + x]] = b_ok[ib[blk.b + x]] = True
            found = True
        if not found:
            return


def _item(page: int, reason: str, category: str, quote: str | None = None, suggestion: str | None = None,
          located: bool | None = None, confidence: float | None = None, bbox: list[float] | None = None) -> dict:
    item = {"page": page, "quote": quote, "suggestion": suggestion, "reason": reason, "category": category,
            "source": "crosscheck", "located": located, "confidence": confidence}
    if bbox is not None:  # only on items about a PaddleOCR line (the API leaves the field out otherwise)
        item["bbox"] = bbox
    return item


def _ratio(a: list[str], b: list[str]) -> float | None:
    if not a and not b:
        return None
    return round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 4)


def _compact(text: str) -> str:
    return _SEP.sub("", guards.match_key(text))


def value_items(page: int, nuqta: str, lines: list[OcrLine]) -> list[dict]:
    """Protected values (app/answer/guards.py PROTECTED) that only one reading has. Separators and digit shapes are
    ignored (١٢/٠٥ = 12/05 = 12 / 05), so only a different value is reported."""
    paddle = "\n".join(ln.text for ln in lines)
    stream_n, stream_p = _compact(nuqta), _compact(paddle)
    out, seen = [], set()
    for m in guards.PROTECTED.finditer(nuqta):
        c = _compact(m.group(0))
        if c and c not in stream_p and c not in seen:
            seen.add(c)
            out.append(_item(page, "Nuqta read this value, but PaddleOCR read no such value on the page: check it "
                                   "on the scan", "value_mismatch", quote=m.group(0), located=True))
    for ln in lines:
        for m in guards.PROTECTED.finditer(ln.text):
            c = _compact(m.group(0))
            if c and c not in stream_n and c not in seen:
                seen.add(c)
                out.append(_item(page, f"PaddleOCR read the value {m.group(0)} on this line (confidence "
                                       f"{ln.confidence:.2f}), but Nuqta's reading does not contain it: check it on "
                                       "the scan", "value_mismatch", quote=m.group(0), located=False,
                                 suggestion=m.group(0), confidence=ln.confidence, bbox=list(ln.bbox)))
    return out


def text_layer_value_items(page: int, text: str, reader: str, layer: str) -> list[dict]:
    """Protected values that the page text (read by `reader`) and the PDF's own text layer don't share. Separators and
    digit shapes are ignored, as in `value_items`."""
    stream_t, stream_l = _compact(text), _compact(layer)
    out, seen = [], set()
    for m in guards.PROTECTED.finditer(layer):
        c = _compact(m.group(0))
        if c and c not in stream_t and c not in seen:
            seen.add(c)
            out.append(_item(page, f"The PDF's own text layer has the value {m.group(0)}, but {reader}'s reading "
                                   "does not contain it: check it on the scan", "value_mismatch", quote=m.group(0),
                             located=False, suggestion=m.group(0)))
    for m in guards.PROTECTED.finditer(text):
        c = _compact(m.group(0))
        if c and c not in stream_l and c not in seen:
            seen.add(c)
            out.append(_item(page, f"{reader} read this value, but the PDF's own text layer has no such value: check "
                                   "it on the scan", "value_mismatch", quote=m.group(0), located=True))
    return out


def crosscheck(page: int, nuqta: str, lines: list[OcrLine], s: Settings) -> tuple[list[dict], dict]:
    """(review items, agreement) for one Arabic page. `lines`: PaddleOCR's lines of the page (reading order)."""
    n_words = _words(nuqta)
    a = _tokens(n_words)
    b = [(k, li) for li, ln in enumerate(lines) for k, _ in _tokens(ln.text.split())]
    ak, bk = [k for k, _ in a], [k for k, _ in b]
    sm = difflib.SequenceMatcher(None, ak, bk, autojunk=False)
    ops = sm.get_opcodes()
    a_ok, b_ok = [False] * len(a), [False] * len(b)
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for x in range(i2 - i1):
                a_ok[i1 + x] = b_ok[j1 + x] = True
    normalized = round(sm.ratio(), 4) if a or b else None
    _match_remaining(ak, bk, a_ok, b_ok)

    items = value_items(page, nuqta, lines)
    line_items: list[dict] = []
    reported_a: set[int] = set()
    for li, ln in enumerate(lines):
        idx = [j for j, (_, l2) in enumerate(b) if l2 == li]
        if not idx:
            continue
        share = sum(b_ok[j] for j in idx) / len(idx)
        if share >= s.printed_line_agree_min:
            continue
        missed = {j for j in idx if not b_ok[j]}
        aligned = sorted({i for tag, i1, i2, j1, j2 in ops if tag == "replace" and missed & set(range(j1, j2))
                          for i in range(i1, i2) if not a_ok[i]})
        reported_a.update(aligned)
        quote = " ".join(n_words[w] for w in sorted({a[i][1] for i in aligned})) or None
        if quote is None and share == 0:
            line_items.append(_item(page, f"PaddleOCR read this line (confidence {ln.confidence:.2f}), but Nuqta's "
                                          "reading has nothing for it: Nuqta may have left it out. Check it on the "
                                          "scan", "missing_text", suggestion=ln.text, confidence=ln.confidence,
                                    bbox=list(ln.bbox)))
        else:
            line_items.append(_item(page, f"Nuqta and PaddleOCR read this line differently (only {share:.0%} of "
                                          f"PaddleOCR's words are in Nuqta's reading; PaddleOCR confidence "
                                          f"{ln.confidence:.2f}). `quote` is Nuqta's reading, `suggestion` "
                                          "PaddleOCR's: check it on the scan", "line_disagreement", quote=quote,
                                    suggestion=ln.text, located=True if quote else None, confidence=ln.confidence,
                                    bbox=list(ln.bbox)))
    items += line_items

    run: list[int] = []  # Nuqta words that nothing on PaddleOCR's side supports, in runs

    def flush() -> None:
        words = sorted({a[i][1] for i in run})
        if sum(len(a[i][0]) for i in run) >= 2:
            items.append(_item(page, "Nuqta read this, but PaddleOCR's reading of the page has nothing for it: it "
                                     "may be invented (or PaddleOCR missed it). Check it on the scan",
                               "unsupported_text", quote=" ".join(n_words[w] for w in words), located=True))
        run.clear()

    for i in range(len(a)):
        if not a_ok[i] and i not in reported_a:
            run.append(i)
        elif run:
            flush()
    if run:
        flush()

    if len(items) > s.printed_max_review_items:
        rest = len(items) - s.printed_max_review_items
        items = items[:s.printed_max_review_items]
        items.append(_item(page, f"{rest} more disagreements between Nuqta and PaddleOCR on this page are not "
                                 "listed: review the whole page", "line_disagreement"))
    agreement = {
        "raw": _ratio(n_words, [w for ln in lines for w in ln.text.split()]),
        "normalized": normalized,
        "paddleWordsFound": round(sum(b_ok) / len(b), 4) if b else None,
        "nuqtaWordsSupported": round(sum(a_ok) / len(a), 4) if a else None,
    }
    return items, agreement
