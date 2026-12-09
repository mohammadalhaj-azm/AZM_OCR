"""POST /v1/arbitrator/eligibility over the API: the real extraction and LLM client, with fakes for PaddleOCR, Nuqta
and the LLM server (tests/fakes_printed.py)."""

import httpx
import pytest

from app.api.models import ArbitratorEligibilityResult
from tests.fakes_answer import PRINTED, FakeEngine, FakeLlmServer, ocr
from tests.fakes_printed import DOWN, StubNuqta, page_png, printed_services
from tests.test_api import H, make_client, make_settings  # noqa: F401 - fixtures

URL = "/v1/arbitrator/eligibility"
# PaddleOCR's and Nuqta's reading of an Arabic arbitrator CV page
CV = [("المحامي سامي الأحمد", 0.95), ("محكم معتمد لدى مركز التحكيم التجاري", 0.94),
      ("رئيس هيئة التحكيم في 12 قضية", 0.93)]
NUQTA_CV = "المحامي سامي الأحمد\nمحكم معتمد لدى مركز التحكيم التجاري\nرئيس هيئة التحكيم في ١٢ قضية"


def reply(decision="relevant", reason="The document lists arbitration cases.", evidence=None):
    if evidence is None:
        evidence = [{"page": 1, "quote": "محكم معتمد لدى مركز التحكيم التجاري"}]
    return {"evidence": evidence, "decision": decision, "reason": reason}


def post(client, data=None, headers=H, **form):
    return client.post(URL, files={"file": ("cv.png", data or page_png(), "application/octet-stream")},
                       data={k: str(v) for k, v in form.items()}, headers=headers)


@pytest.fixture
def arb_client(make_client, tmp_path):  # noqa: F811 - the fixture from tests.test_api
    def _make(engine=None, nuqta=None, server=None, **settings_kw):
        s = make_settings(tmp_path, **settings_kw)
        server = server or FakeLlmServer(arbitrator_relevance=reply())
        svc = printed_services(s, engine or FakeEngine(ocr(CV)), server, nuqta or StubNuqta(NUQTA_CV))
        c, _ = make_client(services=svc, **settings_kw)
        return c, server
    return _make


def test_relevant_with_verified_evidence(arb_client):
    c, server = arb_client()
    r = post(c)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["isRelevant"] is True and body["status"] == "relevant"
    assert body["reason"] == "The document lists arbitration cases."
    assert body["evidence"] == [{"page": 1, "quote": "محكم معتمد لدى مركز التحكيم التجاري", "verified": True}]
    assert body["processing"]["llm"] == "qwen3:8b" and body["processing"]["printed"]["used"] is True
    assert body["file"]["pages"] == 1 and "warnings" not in body
    assert body["confidence"] == 0.7 and body["confidenceLevel"] == "medium"  # one verified arbitration quote
    assert server.names() == ["arbitrator_relevance"]
    user = server.calls[0]["body"]["messages"][1]["content"]
    assert "[Page 1]" in user and "١٢ قضية" in user  # Nuqta's reading is what the model gets


def test_response_model_returns_the_json_unchanged(arb_client):
    c, _ = arb_client()
    body = post(c).json()
    assert ArbitratorEligibilityResult.model_validate(body).model_dump() == body


def test_not_relevant(arb_client):
    server = FakeLlmServer(arbitrator_relevance=reply("not_relevant", "An invoice, no experience is stated.", []))
    c, _ = arb_client(engine=FakeEngine(ocr(PRINTED)), server=server)
    body = post(c).json()
    assert body["isRelevant"] is False and body["status"] == "not_relevant" and body["evidence"] == []
    assert body["confidence"] == 0.7 and body["confidenceLevel"] == "medium" and "warnings" not in body


def test_model_says_insufficient(arb_client):
    server = FakeLlmServer(arbitrator_relevance=reply("insufficient_information", "Too little text.", []))
    c, _ = arb_client(server=server)
    body = post(c).json()
    assert body["isRelevant"] is False and body["status"] == "insufficient_information"
    assert body["confidence"] is None and body["confidenceLevel"] is None


def test_unverified_evidence_is_not_trusted(arb_client):
    server = FakeLlmServer(arbitrator_relevance=reply(evidence=[{"page": 1, "quote": "قاضٍ سابق لمدة 20 عاما"},
                                                                 {"page": 3, "quote": "محكم معتمد"}]))
    c, _ = arb_client(server=server)
    body = post(c).json()
    assert body["isRelevant"] is False and body["status"] == "insufficient_information"
    assert "was found in the document" in body["reason"] and "none of the evidence" in body["reason"]
    assert [e["verified"] for e in body["evidence"]] == [False, False]


def test_blank_document_needs_no_llm(arb_client):
    c, server = arb_client(engine=FakeEngine(ocr([])))
    body = post(c).json()
    assert body["status"] == "insufficient_information" and body["evidence"] == []
    assert server.calls == [] and "llm" not in body["processing"]


def test_llm_down_is_503(arb_client):
    c, _ = arb_client(server=FakeLlmServer(arbitrator_relevance=httpx.ConnectError("down")))
    r = post(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "llm_unavailable"


def test_nuqta_down(arb_client):
    c, server = arb_client(nuqta=StubNuqta(error=DOWN))
    body = post(c).json()  # default PRINTED_AR_FALLBACK: PaddleOCR's reading, flagged
    assert body["warnings"] == ["printed_ar_unavailable"] and server.names() == ["arbitrator_relevance"]
    assert body["confidence"] == 0.5 and body["confidenceLevel"] == "medium"  # 0.7 - 0.2 for the weaker reading
    c, _ = arb_client(nuqta=StubNuqta(error=DOWN), printed_ar_fallback="fail")
    r = post(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "printed_ar_unavailable"


@pytest.mark.parametrize("setting", ["printed_ar_enabled", "llm_enabled"])
def test_disabled_is_503(arb_client, setting):
    c, _ = arb_client(**{setting: False})
    r = post(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "arbitrator_unavailable"


def test_bad_uploads(arb_client):
    c, _ = arb_client()
    assert post(c, headers={}).status_code == 401
    r = post(c, data=b"not a document")
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_type"


def test_document_text_is_never_logged(arb_client, caplog):
    c, _ = arb_client()
    with caplog.at_level("INFO"):
        assert post(c).status_code == 200
    assert not any("التحكيم" in rec.getMessage() for rec in caplog.records)


# --- Arbitration case documents (not CVs) and the computed confidence ---------------------------------------------
# PaddleOCR's and Nuqta's reading of minutes appointing a tribunal chairman, with anonymised names (as in real,
# redacted samples)
MINUTES = [("إشارة لقضية التحكيم بين كلّ من", 0.95), ("الدكتور: محكم ١ محكماً عن الطرف الأول", 0.94),
           ("رئيساً لهيئة التحكيم في القضية", 0.93)]
NUQTA_MINUTES = "\n".join(text for text, _ in MINUTES)
MINUTES_QUOTES = [{"page": 1, "quote": "إشارة لقضية التحكيم"}, {"page": 1, "quote": "محكم ١ محكماً عن الطرف الأول"},
                  {"page": 1, "quote": "رئيساً لهيئة التحكيم"}]


def test_the_prompt_accepts_arbitration_case_documents():
    from app.arbitrator.prompts import RELEVANCE_PROMPT

    for kind in ("خطاب تعيين محكم", "صك حكم تحكيم", "قرار تحكيم نهائي", "حكم محكمة بتعيين محكم", "هيئة التحكيم"):
        assert kind in RELEVANCE_PROMPT
    assert "does NOT need to be a CV" in RELEVANCE_PROMPT and "anonymised" in RELEVANCE_PROMPT
    assert "usually a CV" not in RELEVANCE_PROMPT


def test_case_document_with_three_verified_quotes_is_high(arb_client):
    server = FakeLlmServer(arbitrator_relevance=reply(evidence=MINUTES_QUOTES,
                                                      reason="Minutes appointing a tribunal chairman."))
    c, _ = arb_client(engine=FakeEngine(ocr(MINUTES)), nuqta=StubNuqta(NUQTA_MINUTES), server=server)
    body = post(c).json()
    assert body["status"] == "relevant" and all(e["verified"] for e in body["evidence"])
    assert body["confidence"] == 0.9 and body["confidenceLevel"] == "high"


def test_not_relevant_against_its_own_arbitration_evidence_is_flagged(arb_client):
    server = FakeLlmServer(arbitrator_relevance=reply("not_relevant", "Not a CV.", MINUTES_QUOTES[1:2]))
    c, _ = arb_client(engine=FakeEngine(ocr(MINUTES)), nuqta=StubNuqta(NUQTA_MINUTES), server=server)
    body = post(c).json()
    assert body["status"] == "not_relevant"  # the service never decides in the model's place
    assert body["warnings"] == ["evidence_conflict"] and body["confidence"] == 0.3 and body["confidenceLevel"] == "low"


def test_court_is_not_an_arbitration_term():
    from app.arbitrator.service import mentions_arbitration

    assert mentions_arbitration("محكماً عن الطرف الأول") and mentions_arbitration("فإن على المحكمين")
    assert mentions_arbitration("Sole arbitrator") and mentions_arbitration("هيئة التحكيم")
    assert not mentions_arbitration("محكمة الاستئناف بمنطقة مكة") and not mentions_arbitration("بالمحكمة")

