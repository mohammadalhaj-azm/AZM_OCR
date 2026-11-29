"""The language routing and the cross-check of Nuqta's and PaddleOCR's readings (pure functions)."""

import pytest

from app.config import Settings
from app.printed.crosscheck import crosscheck
from app.printed.routing import decide_language, language_signals
from app.schemas import OcrLine

S = Settings(_env_file=None)


def lines(*texts, conf=0.95):
    return [OcrLine(text=t, confidence=conf, bbox=[0.1, i / 10, 0.9, (i + 0.8) / 10]) for i, t in enumerate(texts)]


PADDLE = lines("عقد إيجار رقم 4471", "المبلغ 1250 ريال سعودي", "يلتزم المستأجر بدفع الإيجار")


def cats(items):
    return [it["category"] for it in items]


# --- routing ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,lang", [
    ("عقد إيجار رقم 4471\nالمبلغ 1250 ريال سعودي", "ar"),
    ("INVOICE No 4471\nCustomer: Sample Tester", "en"),
    ("Contract between the parties\nالطرف الأول شركة المثال للتجارة", "ar"),  # mixed: Nuqta reads both
    ("INVOICE 4471 Total 1,250.00 USD ختم", "en"),  # a short Arabic stamp on an English page
    ("4471 1250 2024", "en"),  # digits only: PaddleOCR's reading is kept
])
def test_language_of_a_page(text, lang):
    assert decide_language(language_signals(text), S)[0] == lang


def test_no_text_and_overrides():
    empty = language_signals("")
    assert decide_language(empty, S, detected=0)[0] == "no_text"
    assert decide_language(empty, S, blank=True)[0] == "no_text"
    assert decide_language(empty, S, "ar", detected=0, blank=True)[0] == "no_text"  # no ink: nothing to read
    assert decide_language(language_signals("INVOICE"), S, "ar") == ("ar", "lang=ar was requested")
    assert decide_language(language_signals("عقد إيجار رقم المستأجر الأول"), S, "en")[0] == "en"


def test_signals_are_counts_only():
    sig = language_signals("عقد 12 AB")
    assert sig == {"arabicLetters": 3, "latinLetters": 4, "arabicShare": round(3 / 7, 4)}


# --- cross-check -----------------------------------------------------------------------------------------------------

def test_same_text_gives_no_items_and_full_normalized_agreement():
    items, ag = crosscheck(1, "عَقْد إيجار رقم ٤٤٧١\nالمبلغ ١٢٥٠ ريال سعودي\nيلتزم المستأجر بدفع الإيجار", PADDLE, S)
    assert items == []
    assert ag["normalized"] == 1.0 and ag["paddleWordsFound"] == 1.0 and ag["nuqtaWordsSupported"] == 1.0
    assert ag["raw"] < 1.0  # tashkeel and digit shapes differ on the raw words: normalization can't hide that


def test_a_changed_digit_is_a_value_mismatch_both_ways():
    items, _ = crosscheck(1, "عقد إيجار رقم 4471\nالمبلغ ١٢٨٠ ريال سعودي\nيلتزم المستأجر بدفع الإيجار", PADDLE, S)
    values = [it for it in items if it["category"] == "value_mismatch"]
    assert {it["quote"] for it in values} == {"١٢٨٠", "1250"}
    from_paddle = next(it for it in values if it["quote"] == "1250")
    assert from_paddle["located"] is False and from_paddle["bbox"] == PADDLE[1].bbox
    assert from_paddle["confidence"] == 0.95 and from_paddle["source"] == "crosscheck"
    assert items[0]["category"] == "value_mismatch"  # the most important ones first


def test_value_separators_and_digit_shapes_are_not_a_mismatch():
    paddle = lines("تاريخ العقد 12/05/2024 رقم الهوية 1012345678")
    items, _ = crosscheck(1, "تاريخ العقد ١٢ / ٠٥ / ٢٠٢٤ رقم الهوية ١٠١٢٣٤٥٦٧٨", paddle, S)
    assert "value_mismatch" not in cats(items)


def test_a_changed_phrase_is_a_line_disagreement():
    nuqta = "عقد إيجار رقم 4471\nالمبلغ 1250 ريال سعودي\nيلتزم المؤجر بسداد الإيجار"  # two words differ
    items, ag = crosscheck(1, nuqta, PADDLE, S)
    item = next(it for it in items if it["category"] == "line_disagreement")
    assert "المؤجر" in item["quote"] and item["suggestion"] == "يلتزم المستأجر بدفع الإيجار"
    assert item["bbox"] == PADDLE[2].bbox and item["located"] is True
    assert ag["normalized"] < 1.0


def test_a_dropped_line_is_missing_text():
    items, _ = crosscheck(1, "عقد إيجار رقم 4471\nيلتزم المستأجر بدفع الإيجار", PADDLE, S)
    missing = [it for it in items if it["category"] == "missing_text"]
    assert len(missing) == 1 and missing[0]["suggestion"] == "المبلغ 1250 ريال سعودي" and missing[0]["quote"] is None
    assert "value_mismatch" in cats(items)  # 1250 is gone too


def test_an_added_line_is_unsupported_text():
    nuqta = "عقد إيجار رقم 4471\nالمبلغ 1250 ريال سعودي\nيلتزم المستأجر بدفع الإيجار\nويتنازل عن جميع حقوقه"
    items, ag = crosscheck(1, nuqta, PADDLE, S)
    assert cats(items) == ["unsupported_text"] and items[0]["quote"] == "ويتنازل عن جميع حقوقه"
    assert ag["paddleWordsFound"] == 1.0 and ag["nuqtaWordsSupported"] < 1.0


def test_text_read_in_another_order_is_not_flagged():
    """Table columns or side notes that the two engines read in a different order."""
    paddle = lines("الاسم محمد أحمد", "الجنسية سعودي", "المهنة مهندس مدني")
    nuqta = "المهنة مهندس مدني\nالاسم محمد أحمد\nالجنسية سعودي"
    items, ag = crosscheck(1, nuqta, paddle, S)
    assert items == [] and ag["paddleWordsFound"] == 1.0 and ag["normalized"] < 1.0


def test_markdown_tables_are_compared_on_their_text():
    paddle = lines("البند القيمة", "الإيجار 1250")
    nuqta = "<table><tr><td>البند</td><td>القيمة</td></tr><tr><td>الإيجار</td><td>١٢٥٠</td></tr></table>"
    items, _ = crosscheck(1, nuqta, paddle, S)
    assert items == []


def test_alef_and_ta_marbuta_forms_are_not_disagreements():
    items, _ = crosscheck(1, "اتفاقيه الايجار", lines("اتفاقية الإيجار"), S)
    assert items == []


def test_too_many_items_are_capped_with_a_summary():
    s = S.model_copy(update={"printed_max_review_items": 2})
    paddle = lines(*[f"سطر رقم {i} من الصفحة" for i in range(10)])
    items, _ = crosscheck(1, "نص مختلف تماما", paddle, s)
    assert len(items) == 3 and "more disagreements" in items[-1]["reason"]


def test_paddles_own_arabic_errors_are_not_flagged():
    """Measured on a real page (a Nafith promissory note, 2026-11-29): PaddleOCR glues words, drops letters and its
    English recognizer adds Latin junk to Arabic boxes. Nuqta read the page right."""
    paddle = [OcrLine(text=t, confidence=c, bbox=[0.1, i / 10, 0.9, (i + 0.8) / 10]) for i, (t, c) in enumerate([
        ("تفاصيل السند دالة السند il تمت الموافقة algal", 0.93),
        ("قيمة السندرقماً 1,300", 0.88),
        ("مدينة الوفاء clgl واحد ألف و تلادثمائة رال سعودي J l", 0.85),
        ("الإسم py شركة بعد أول السعودية للتصالات", 0.92),
        ("7001790299 الرقم الوطني الموحد gall igl l", 0.92),
        ("وفمبراافقامسماداأرة 1448 l16 l-2:07,202626", 0.68),  # PaddleOCR itself is unsure: not used
    ])]
    nuqta = ("تفاصيل السند حالة السند تمت الموافقة قيمة السند رقماً 1,300 ر.س مدينة الوفاء واحد ألف و ثلاثمائة "
             "ريال سعودي الإسم شركة بعد أول السعودية للاتصالات الرقم الوطني الموحد 7001790299 نوفمبر 26, 2026, 2:07 م "
             "الخميس 16 جمادى الآخرة 1448 ه")
    items, ag = crosscheck(1, nuqta, paddle, S)
    # No number is flagged; PaddleOCR's worst lines may still cost a text flag or two (3 on the whole real page)
    assert not [it for it in items if it["category"] == "value_mismatch"] and len(items) <= 2


def test_a_single_swapped_word_in_a_short_line_is_caught():
    nuqta = "عقد إيجار رقم 4471\nالمبلغ 1250 ريال سعودي\nيلتزم المؤجر بدفع الإيجار"  # المستأجر -> المؤجر
    items, ag = crosscheck(1, nuqta, PADDLE, S)
    assert [it["category"] for it in items] == ["line_disagreement"] and ag["normalized"] < 1.0


def test_a_digit_run_missing_on_either_side_is_reported():
    paddle = lines("رقم الهوية 2074579950")
    items, _ = crosscheck(1, "رقم الهوية 207457995", paddle, S)  # Nuqta dropped a digit
    assert [it["quote"] for it in items if it["category"] == "value_mismatch"] == ["2074579950"]


def test_words_confirmed_elsewhere_and_non_latin_junk_are_not_flagged():
    paddle = lines("الدائن شركة المثال للتجارة", "أتعهد بأن أدفع لأرشركة د أ للتجا دون شرط",
                   "الإطلاع ξuby تاريخ الإستحقاق")
    nuqta = "الدائن شركة المثال للتجارة\nأتعهد بأن أدفع لأمر شركة المثال للتجارة دون شرط\nالإطلاع تاريخ الإستحقاق"
    items, _ = crosscheck(1, nuqta, paddle, S)
    assert items == []


def test_markdown_mode_markup_and_image_placeholders_are_ignored():
    paddle = lines("تفاصيل المدين", "الإسم", "رقم الهوية 2074579950")
    nuqta = "**تفاصيل المدين**\n<img>image here</img>\n**الإسم**\n**رقم الهوية**\n2074579950"
    items, _ = crosscheck(1, nuqta, paddle, S)
    assert items == []
