"""Which engine reads a printed page: Nuqta (Arabic) or PaddleOCR (English). Pure functions, no I/O.

Every scanned page or image is OCR'd by PaddleOCR first. Both of its recognizers read every text box, so its reading
shows the page's script even where the Arabic is badly read. A page is Arabic when its reading has at least
PRINTED_AR_MIN_LETTERS Arabic letters and they are at least PRINTED_AR_MIN_SHARE of all letters; pages with Arabic
and English go to Nuqta too (it reads the English on Arabic pages). The thresholds are STARTING VALUES, NOT
CALIBRATED: `route.signals` shows the numbers each page was decided on.
"""

from typing import Literal

from app.config import Settings
from app.ocr.merge import count_arabic, count_latin

Language = Literal["ar", "en", "no_text"]
LangOverride = Literal["auto", "ar", "en"]
NUQTA = "nuqta"


def language_signals(text: str) -> dict:
    """Letter counts of PaddleOCR's reading. Numbers only (no text)."""
    ar, lat = count_arabic(text), count_latin(text)
    return {"arabicLetters": ar, "latinLetters": lat,
            "arabicShare": round(ar / (ar + lat), 4) if ar + lat else None}


def decide_language(sig: dict, s: Settings, override: LangOverride = "auto", detected: int = 1,
                    blank: bool = False) -> tuple[Language, str]:
    """(language, reason). detected: text regions PaddleOCR's detector found; blank: the page has no ink."""
    if blank:
        return "no_text", "no ink on the page"
    if override != "auto":
        return override, f"lang={override} was requested"
    ar, share = sig["arabicLetters"], sig["arabicShare"]
    if share is None:
        if detected == 0:
            return "no_text", "PaddleOCR found no text regions"
        return "en", "PaddleOCR read no letters (digits or symbols only): its reading is kept"
    if ar >= s.printed_ar_min_letters and share >= s.printed_ar_min_share:
        return "ar", f"{ar} Arabic letters ({share:.0%} of the letters PaddleOCR read)"
    if ar:
        return "en", f"only {ar} Arabic letters ({share:.0%} of the letters PaddleOCR read)"
    return "en", "no Arabic letters in PaddleOCR's reading"
