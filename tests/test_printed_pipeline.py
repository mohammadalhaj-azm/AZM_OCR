"""Printed extract-and-answer end to end in the pipeline (app/printed via app/pipeline.py), with a scripted PaddleOCR
engine, a stub Nuqta backend and a scripted LLM server."""

import pytest

from app.config import Settings
from app.pipeline import analyze
from app.printed import PRINTED_TASK, PrintedUnavailable
from tests.fakes_answer import PRINTED, FakeEngine, FakeLlmServer, ocr, png, question_count
from tests.fakes_printed import ARABIC, DOWN, NUQTA_SAME, StubNuqta, page_png, printed_services

S = Settings(_env_file=None, ocr_warmup=False)


def run(engine, nuqta=None, server=None, questions=(), settings=S, data=None, enabled=True, **opts):
    svc = printed_services(settings, engine, server, nuqta, enabled)
    return analyze(data or page_png(), "doc.png", svc, task=PRINTED_TASK,
                   answer={"questions": list(questions), **opts})


def answers(answer, quote):
    def reply(user):
        return {"answers": [{"index": i + 1, "found": True, "answer": answer,
                             "citations": [{"page": 1, "quote": quote}]} for i in range(question_count(user))]}
    return reply


def test_arabic_page_is_read_by_nuqta_and_checked_with_paddle():
    nuqta = StubNuqta()
    server = FakeLlmServer(document_qa=answers("١٢٥٠ ريال", "المبلغ ١٢٥٠ ريال سعودي"))
    out = run(FakeEngine(ocr(ARABIC)), nuqta, server, questions=["ما هو مبلغ الإيجار؟"])
    page = out["pages"][0]
    assert nuqta.calls == 1 and page["engine"] == "nuqta" and page["text"] == NUQTA_SAME  # as the model wrote it
    assert page["confidence"] is None  # no calibrated confidence exists
    assert [r["engine"] for r in page["readings"]] == ["nuqta", "paddleocr"]
    route = page["route"]
    assert route["language"] == "ar" and route["decidedBy"] == "language" and route["kind"] == "printed"
    assert route["engines"] == ["nuqta", "paddleocr"] and route["signals"]["arabicLetters"] >= 20
    assert page["agreement"]["normalized"] == 1.0 and out["review"] == []
    assert out["correction"] == {"status": "skipped", "model": None}  # not corrected by default
    assert server.names() == ["document_qa"]
    a = out["answers"][0]
    assert a["status"] == "answered" and a["citations"][0]["verified"] is True and a["needsReview"] is False
    p = out["processing"]["printed"]
    assert p["used"] is True and p["revision"] == "abc123" and p["minLetters"] == S.printed_ar_min_letters
    assert "routing" not in out["processing"] and out["routing"]["document"] == "printed"
    assert out["timingsMs"]["nuqtaPages"] == 1


def test_the_page_image_follows_the_model_card_size():
    nuqta = StubNuqta()
    run(FakeEngine(ocr(ARABIC)), nuqta)
    h, w = nuqta.images[0].shape[:2]
    assert abs(h * w - 2_400_000) / 2_400_000 < 0.01  # the 150-DPI page, enlarged to the training size


def test_english_page_stays_on_paddleocr():
    nuqta = StubNuqta()
    out = run(FakeEngine(ocr(PRINTED)), nuqta)
    page = out["pages"][0]
    assert nuqta.calls == 0 and page["engine"] == "paddleocr" and page["route"]["language"] == "en"
    assert page["confidence"] == pytest.approx(0.98, abs=0.01) and "agreement" not in page
    assert out["processing"]["printed"]["used"] is False


def test_a_value_mismatch_flags_the_answer_that_cites_it():
    wrong = NUQTA_SAME.replace("١٢٥٠", "١٢٨٠")
    server = FakeLlmServer(document_qa=answers("١٢٨٠ ريال", "المبلغ ١٢٨٠ ريال"))
    out = run(FakeEngine(ocr(ARABIC)), StubNuqta(wrong), server, questions=["ما هو المبلغ؟"])
    values = [it for it in out["review"] if it["category"] == "value_mismatch"]
    assert {it["quote"] for it in values} == {"١٢٨٠", "1250"}
    assert out["answers"][0]["needsReview"] is True  # its citation overlaps a review item


def test_nuqta_down_falls_back_to_paddle_flagged():
    out = run(FakeEngine(ocr(ARABIC)), StubNuqta(error=DOWN))
    page = out["pages"][0]
    assert page["engine"] == "paddleocr" and page["warnings"] == ["printed_ar_unavailable"]
    assert page["route"]["language"] == "ar" and page["route"]["engines"] == ["paddleocr"]
    item = out["review"][0]
    assert item["category"] == "unavailable" and item["source"] == "printed" and "ConnectError" in item["reason"]


def test_nuqta_down_fails_the_job_when_configured():
    fail = S.model_copy(update={"printed_ar_fallback": "fail"})
    with pytest.raises(PrintedUnavailable):
        run(FakeEngine(ocr(ARABIC)), StubNuqta(error=DOWN), settings=fail)


def test_disabled_model_falls_back_to_paddle():
    out = run(FakeEngine(ocr(ARABIC)), enabled=False)
    assert out["pages"][0]["warnings"] == ["printed_ar_unavailable"]


def test_lang_override():
    nuqta = StubNuqta()
    out = run(FakeEngine(ocr(ARABIC)), nuqta, lang="en")
    assert nuqta.calls == 0 and out["pages"][0]["engine"] == "paddleocr"
    out = run(FakeEngine(ocr(PRINTED)), nuqta, lang="ar")
    assert nuqta.calls == 1 and out["pages"][0]["engine"] == "nuqta"
    assert out["pages"][0]["route"]["reasons"] == ["lang=ar was requested"]


def test_model_warnings_become_review_items():
    out = run(FakeEngine(ocr(ARABIC)), StubNuqta(NUQTA_SAME, finish="length"))
    page = out["pages"][0]
    assert page["readings"][0]["warnings"] == ["truncated"]
    assert any(it["category"] == "model_warning" and "cut off" in it["reason"] for it in out["review"])


def test_cross_check_can_be_switched_off():
    out = run(FakeEngine(ocr(ARABIC)), StubNuqta(NUQTA_SAME.replace("١٢٥٠", "١٢٨٠")), crossCheck=False)
    assert out["review"] == [] and out["pages"][0]["agreement"] is None
    assert out["processing"]["printed"]["crossCheck"] is False


def test_correction_on_request_uses_nuqtas_text():
    server = FakeLlmServer()
    out = run(FakeEngine(ocr(ARABIC)), StubNuqta(), server, correct=True)
    assert out["correction"]["status"] == "done"
    user = server.calls[0]["body"]["messages"][1]["content"]
    assert "Arabic document OCR model" in user and "⟦P1⟧" in user and "٤٤٧١" not in user  # values masked


def test_blank_and_inked_pages_without_text():
    out = run(FakeEngine(ocr([])), data=page_png())
    page = out["pages"][0]
    assert page["route"]["kind"] == "no_text" and page["route"]["uncertain"] is False and out["review"] == []
    out = run(FakeEngine(ocr([])), data=page_png(marks=True))
    page = out["pages"][0]
    assert page["route"]["kind"] == "no_text" and page["route"]["uncertain"] is True
    assert out["review"][0]["category"] == "routing" and out["routing"]["uncertainPages"] == [1]


def test_pages_keep_their_order_when_read_concurrently():
    texts = [f"الصفحة رقم {i} من عقد الإيجار المبرم بين الطرفين" for i in (1, 2, 3)]
    engine = FakeEngine(*[ocr([(t, 0.95)]) for t in texts])
    out = run(engine, StubNuqta(texts), data=png(3))
    assert [p["page"] for p in out["pages"]] == [1, 2, 3]
    assert all(p["engine"] == "nuqta" for p in out["pages"])
    assert out["timingsMs"]["nuqtaPages"] == 3
