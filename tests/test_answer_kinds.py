"""The service's own checks of the LLM's answers (app/answer/kinds.py)."""

import pytest

from app.answer.kinds import clash, question_kind, value_kind


@pytest.mark.parametrize("question,kind", [
    ("ما هو رقم الهوية", "number"), ("ما هو رقم السند", "number"), ("ما هو تاريخ الاصدار او الانشاء", "date"),
    ("ما هو اسم المدين او محرر السند", "name"), ("من وقّع السند؟", "name"), ("What is the debtor's name?", "name"),
    ("قيمة السند او مبلغ السند", "amount"), ("ما هي مدينة الوفاء", "place"), ("ما الغرض من العقد؟", "text"),
])
def test_question_kind(question, kind):
    assert question_kind(question) == kind


@pytest.mark.parametrize("value,kind", [
    ("2074579950", "number"), ("الخميس 16 جمادي الآخرة 1448 ه", "date"), ("نوفمبر 26, 2026", "date"),
    ("نوفمبر", "date"), ("12/05/2024", "date"), ("1,300 ر.س", "amount"), ("لدى الإطلاع", "text"),
    ("محمد رمضان", "text"), ("رجب", "text"),  # Hijri months are also personal names
    ("شركة بعد أول السعودية للاتصالات", "text"),
])
def test_value_kind(value, kind):
    assert value_kind(value) == kind


def test_clash():
    assert clash("ما هو اسم المدين", "نوفمبر 26, 2026, 2:07 م") == "a date given as a name"
    assert clash("ما هو اسم المدين", "نوفمبر") == "a date given as a name"
    assert clash("ما هو اسم المدين", "محمد رمضان") is None
    assert clash("ما هو رقم الهوية", "2074579950") is None
    assert clash("ما هو رقم الهوية", "محمد أحمد") == "a number without any digit"
    assert clash("تاريخ الاستحقاق", "لدى الإطلاع") is None  # a date in words: unsure, so it passes
    assert clash("ما هي مدينة الوفاء", "1,300 ر.س") == "a amount given as a place"
