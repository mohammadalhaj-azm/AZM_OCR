"""What kind of value a question asks for, and what kind a value is: deterministic checks of the LLM's answers (pure
functions, no I/O).

Measured on a real promissory note whose debtor-name field is empty (2026-11-29): qwen3:8b answered the name question
with the signing date printed after the label ("نوفمبر 26, 2026"), and once with a word that is not in the document
("نوعاً"). Asked to classify its own answers, it labelled "ما هو رقم الهوية" as a name question, so its labels can't be
used for checking. These rules only reject clear contradictions; anything unsure passes (and is still cited).

    question_kind: name | number | date | amount | place | text   (from words of the question, Arabic or English)
    value_kind:    date | amount | number | text                  (from the value itself)
    clash:         a date / amount / number given as a name or a place; a "number" without a digit
"""

import re

_D = "0-9٠-٩۰-۹"
_ANY_DIGIT = re.compile(f"[{_D}]")
_GREGORIAN = ("يناير|فبراير|مارس|أبريل|ابريل|إبريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر|"
              "january|february|march|april|june|july|august|september|october|november|december")
# Hijri and Levantine month names are also personal names (رمضان، رجب، شعبان، صفر): a date only next to a digit
_MONTHS = (_GREGORIAN + "|كانون|شباط|آذار|اذار|نيسان|أيار|ايار|حزيران|تموز|آب|أيلول|ايلول|تشرين|"
           "محرم|صفر|ربيع|جمادى|جمادي|رجب|شعبان|رمضان|شوال|القعدة|الحجة")
_MONTH = re.compile(rf"(?<![\w])({_MONTHS})(?![\w])", re.IGNORECASE)
_ONLY_GREGORIAN = re.compile(rf"^\W*({_GREGORIAN})\W*$", re.IGNORECASE)
_NUMERIC_DATE = re.compile(rf"[{_D}]{{1,4}}\s*[/\-.]\s*[{_D}]{{1,2}}\s*[/\-.]\s*[{_D}]{{1,4}}"
                           rf"|[{_D}]{{1,4}}\s*(هـ|ه|م)(?![\w])")
_CURRENCY = re.compile(r"ريال|ر\.س|درهم|دينار|جنيه|دولار|يورو|\bSAR\b|\bUSD\b|\bAED\b|\bEUR\b|[$€£﷼]",
                       re.IGNORECASE)

# Question words, in order: the first kind that matches wins ("رقم الهوية" is a number, not a name)
_ASKS = [
    ("number", re.compile(r"رقم|هوية|جوال|هاتف|سجل|\bid\b|number|phone|mobile|reference|\bno\.", re.IGNORECASE)),
    ("date", re.compile(r"تاريخ|متى|\bdate\b|\bwhen\b", re.IGNORECASE)),
    ("amount", re.compile(r"مبلغ|قيمة|\bكم\b|amount|total|price|\bsum\b", re.IGNORECASE)),
    ("place", re.compile(r"مدينة|عنوان|مكان|\bأين\b|\bاين\b|\bcity\b|address|where|place", re.IGNORECASE)),
    ("name", re.compile(r"اسم|إسم|^\s*(من|مَن)\s|من هو|من هي|\bname\b|\bwho\b", re.IGNORECASE)),
]


def question_kind(question: str) -> str:
    for kind, pattern in _ASKS:
        if pattern.search(question):
            return kind
    return "text"


def value_kind(value: str) -> str:
    v = value.strip()
    digits = len(_ANY_DIGIT.findall(v))
    if _NUMERIC_DATE.search(v) or (digits and _MONTH.search(v)) or _ONLY_GREGORIAN.match(v):
        return "date"
    if digits and _CURRENCY.search(v):
        return "amount"
    letters = sum(1 for ch in v if ch.isalpha())
    if digits and digits >= letters:
        return "number"
    return "text"


def clash(question: str, value: str) -> str | None:
    """Why `value` can't be the answer to `question`, or None (also when unsure)."""
    asks, kind = question_kind(question), value_kind(value)
    if asks in ("name", "place") and kind in ("date", "amount", "number"):
        return f"a {kind} given as a {asks}"
    if asks == "number" and not _ANY_DIGIT.search(value):
        return "a number without any digit"
    return None
