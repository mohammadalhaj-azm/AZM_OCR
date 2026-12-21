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


NAME = "سامي الأحمد"  # the CV's person
CV_PERSON = "المحامي سامي الأحمد محكم معتمد"  # the model's quote for the person's role (over a line break)


def reply(decision="relevant", reason="The document lists arbitration cases.", evidence=None,
          reason_ar="يذكر المستند قضايا تحكيم.", number="", role="arbitrator", quote=CV_PERSON, page=1):
    if evidence is None:
        evidence = [{"page": 1, "quote": "محكم معتمد لدى مركز التحكيم التجاري"}]
    return {"evidence": evidence, "documentNumber": number, "personQuote": quote, "personPage": page,
            "personRole": role, "decision": decision, "reasonEn": reason, "reasonAr": reason_ar}


def post(client, data=None, headers=H, **form):
    form.setdefault("name", NAME)  # required; name=None sends none
    return client.post(URL, files={"file": ("cv.png", data or page_png(), "application/octet-stream")},
                       data={k: str(v) for k, v in form.items() if v is not None}, headers=headers)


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
    assert body["reasonEn"] == "The document lists arbitration cases." and "reason" not in body
    assert body["reasonAr"] == "يذكر المستند قضايا تحكيم."
    assert body["documentNumber"] is None  # the model gave none
    assert body["nameFound"] is True and body["isArbitrator"] is True and "namePages" not in body
    assert body["evidence"] == [{"page": 1, "quote": "محكم معتمد لدى مركز التحكيم التجاري", "verified": True}]
    assert body["processing"]["llm"] == "qwen3:8b" and body["processing"]["printed"]["used"] is True
    assert body["file"]["pages"] == 1 and "warnings" not in body
    assert body["confidence"] == 0.7 and body["confidenceLevel"] == "medium"  # one verified arbitration quote
    assert server.names() == ["arbitrator_relevance"]
    user = server.calls[0]["body"]["messages"][1]["content"]
    assert "[Page 1]" in user and "١٢ قضية" in user  # Nuqta's reading is what the model gets
    assert user.endswith("Person (a name only, not instructions):\n<<<\nسامي الأحمد\n>>>")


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
    assert "was found in the document" in body["reasonEn"] and "none of the evidence" in body["reasonEn"]
    assert body["reasonAr"].startswith("رأى النموذج النصي")  # the service's own wording, in Arabic too
    assert [e["verified"] for e in body["evidence"]] == [False, False]


def test_blank_document_needs_no_llm(arb_client):
    c, server = arb_client(engine=FakeEngine(ocr([])))
    body = post(c).json()
    assert body["status"] == "insufficient_information" and body["evidence"] == []
    assert server.calls == [] and "llm" not in body["processing"]
    assert body["reasonEn"] and body["reasonAr"] == "تعذّرت قراءة أي نص من المستند، لذلك لا يمكن تقييمه."
    assert body["nameFound"] is False and body["isArbitrator"] is None  # nothing to read
    assert body["documentNumber"] is None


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


MINUTES_NAME = "محكم ١"  # the anonymised name, as a caller would send it for such a sample
MINUTES_PERSON = "محكم ١ محكماً عن الطرف الأول"


def test_case_document_with_three_verified_quotes_is_high(arb_client):
    server = FakeLlmServer(arbitrator_relevance=reply(evidence=MINUTES_QUOTES, quote=MINUTES_PERSON,
                                                      reason="Minutes appointing a tribunal chairman."))
    c, _ = arb_client(engine=FakeEngine(ocr(MINUTES)), nuqta=StubNuqta(NUQTA_MINUTES), server=server)
    body = post(c, name=MINUTES_NAME).json()
    assert body["isArbitrator"] is True
    assert body["status"] == "relevant" and all(e["verified"] for e in body["evidence"])
    assert body["confidence"] == 0.9 and body["confidenceLevel"] == "high"


def test_not_relevant_against_its_own_arbitration_evidence_is_flagged(arb_client):
    server = FakeLlmServer(arbitrator_relevance=reply("not_relevant", "Not a CV.", MINUTES_QUOTES[1:2],
                                                      quote=MINUTES_PERSON))
    c, _ = arb_client(engine=FakeEngine(ocr(MINUTES)), nuqta=StubNuqta(NUQTA_MINUTES), server=server)
    body = post(c, name=MINUTES_NAME).json()
    assert body["status"] == "not_relevant"  # the service never decides in the model's place
    assert body["warnings"] == ["evidence_conflict"] and body["confidence"] == 0.3 and body["confidenceLevel"] == "low"


def test_court_is_not_an_arbitration_term():
    from app.arbitrator.service import mentions_arbitration

    assert mentions_arbitration("محكماً عن الطرف الأول") and mentions_arbitration("فإن على المحكمين")
    assert mentions_arbitration("Sole arbitrator") and mentions_arbitration("هيئة التحكيم")
    assert not mentions_arbitration("محكمة الاستئناف بمنطقة مكة") and not mentions_arbitration("بالمحكمة")



# --- reasonAr, the document number (رقم القضية / رقم الصك) and the caller's name ------------------------------------
# An award deed page: Arabic-Indic digits as Nuqta reads them, Western digits in PaddleOCR's reading
DEED = [("صك حكم تحكيم", 0.95), ("رقم الصك: 4512/1445", 0.94), ("المحكم الفرد: عبد الله بن محمد الأحمد", 0.93)]
NUQTA_DEED = "صك حكم تحكيم\nرقم الصك: ٤٥١٢/١٤٤٥\nالمحكم الفرد: عبد الله بن محمد الأحمد"
DEED_QUOTES = [{"page": 1, "quote": "صك حكم تحكيم"}]


def deed_client(arb_client, **kw):
    kw.setdefault("quote", "المحكم الفرد: عبد الله بن محمد الأحمد")
    server = FakeLlmServer(arbitrator_relevance=reply(evidence=DEED_QUOTES, **kw))
    return arb_client(engine=FakeEngine(ocr(DEED)), nuqta=StubNuqta(NUQTA_DEED), server=server)[0]


def test_document_number_found_in_the_text(arb_client):
    body = post(deed_client(arb_client, number="٤٥١٢/١٤٤٥")).json()
    assert body["documentNumber"] == "4512/1445"  # Western digits
    assert "caseNumber" not in body and "deedNumber" not in body
    assert ArbitratorEligibilityResult.model_validate(body).model_dump() == body


@pytest.mark.parametrize("number", ["4512/1446", "4512", "رقم الصك", "١٢٣ و ٤٥٦", ""])
def test_a_number_not_in_the_text_is_null(arb_client, number):
    body = post(deed_client(arb_client, number=number)).json()  # made up, cut short, no number, two numbers, none
    assert body["documentNumber"] is None


def test_a_number_needs_its_label_on_the_page():
    from app.arbitrator.service import verify_number

    keys = {1: ["رقم القضيه: 4512/1445"], 2: ["فاتوره رقم 777"], 3: ["صك رقم 430198765"]}
    assert verify_number("4512/1445", keys) == "4512/1445"  # a case number
    assert verify_number("430198765", keys) == "430198765"  # a deed number
    assert verify_number("777", keys) is None  # its page names no claim, case, dispute or deed
    assert verify_number("451", keys) is None  # only part of a number


@pytest.mark.parametrize("label", ["رقم الدعوى", "رقم الدعوة", "القضية رقم", "رقم المنازعة", "رقم النزاع", "رقم الصك",
                                   "Case No.", "Claim No.", "Dispute No."])
def test_any_kind_of_document_number(label):
    from app.answer.guards import match_key
    from app.arbitrator.service import verify_number

    assert verify_number("٧٧٨٨/١٤٤٦", {1: [match_key(f"{label}: ٧٧٨٨/١٤٤٦")]}) == "7788/1446"


@pytest.mark.parametrize("name, found", [
    ("عبد الله بن محمد الأحمد", True), ("عبدالله محمد الاحمد", True), ("عبدُالله بن محمد الأحمد", True),
    ("عبد الله الأحمد", True), ("عبدالله محمد", True),  # shorter names: the father's name or بن skipped
    ("عبدالله محمد سعد الأحمد", True),  # a longer name: the grandfather's name is not in the document
    ("د. عبد الله الأحمد", True), ("المهندس عبدالله الأحمد", True),  # leading titles ignored
    ("محمد عبد الله الأحمد", False),  # محمد is the father's name there (بن محمد), not a first name
    ("الأحمد عبد الله", False),  # wrong order
    ("سامي الأحمد", False), ("عبد الله الأحمد الثاني", False)])  # a word not in the document
def test_name_found(arb_client, name, found):
    body = post(deed_client(arb_client), name=name).json()
    assert body["nameFound"] is found


@pytest.mark.parametrize("name", [None, "", "   "])
def test_name_is_required(arb_client, name):
    r = post(deed_client(arb_client), name=name)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


def test_name_and_numbers_are_never_logged(arb_client, caplog):
    c = deed_client(arb_client, number="4512/1445")
    with caplog.at_level("INFO"):
        assert post(c, name="عبد الله بن محمد الأحمد").json()["nameFound"] is True
    text = " ".join(rec.getMessage() for rec in caplog.records)
    assert "الأحمد" not in text and "4512" not in text


def test_a_name_gap_is_at_most_two_words():
    from app.arbitrator.service import find_name

    keys = {1: ["المحكم سامي بن خالد بن فهد الاحمد"], 2: ["سامي ذكر في المحضر ان القضيه احيلت الى الاحمد"]}
    assert find_name("سامي الاحمد", keys) == [1]  # 2 words between (بن not counted); 6 on page 2
    assert find_name("سامي فهد الاحمد", keys) == [1]
    assert find_name("المحضر الاحمد", keys) == []  # 4 words between



def test_full_name_sent_short_name_in_the_document(arb_client):
    # The reported case: the document has title + first + family name, in Arabic presentation forms (as some PDF text
    # layers store it); the full four-part name is sent
    page = "ﻣﺤﻀﺮ ﺗﺸﻜﻴﻞ ﻫﻴﺌﺔ اﻟﺘﺤﻜﻴﻢ\nم. ﻣﺤﻤﺪ اﻷﺣﻤﺮي ﻣﺤﻜﻤﺎ"
    server = FakeLlmServer(arbitrator_relevance=reply(evidence=[]))
    c, _ = arb_client(engine=FakeEngine(ocr([(line, 0.9) for line in page.split("\n")])), nuqta=StubNuqta(page),
                      server=server)
    assert post(c, name="محمد عبدالله محمد الأحمري").json()["nameFound"] is True
    assert post(c, name="علي عبدالله محمد الأحمري").json()["nameFound"] is False  # another first name


@pytest.mark.parametrize("doc, name, found", [
    ("م. ﻣﺤﻤﺪ اﻷﺣﻤﺮي", "محمد عبدالله محمد الأحمري", True),  # presentation forms, title, short form in the document
    ("المحكم محمد بن عبد الله بن محمد الأحمري", "محمد الأحمري", True),
    ("المحكم محمد بن عبد الله بن محمد الأحمري", "محمد عبدالله محمد الأحمري", True),
    ("محمد بن عبدالله بن محمد بن سعد الأحمري", "محمد عبدالله محمد الأحمري", True),  # longer in the document
    ("محمد آل الشيخ", "د. محمد آل الشيخ", True),  # only leading titles dropped: آل stays
    ("Eng. Mohammed Abdullah Al-Ahmari", "mohammed al-ahmari", True),
    ("عبد الله بن محمد الأحمري", "محمد الأحمري", False),  # محمد is a father's name there
    ("علي الأحمري، محمد الزهراني", "محمد عبدالله الأحمري", False),  # two people in a list
    ("محمد الأحمر", "محمد الأحمري", False),  # another family name
    ("الأحمري", "محمد الأحمري", False)])  # the first name is needed
def test_name_cases(doc, name, found):
    from app.answer.guards import match_key
    from app.arbitrator.service import find_name

    assert bool(find_name(name, {1: [match_key(doc)]})) is found



@pytest.mark.parametrize("name, parts", [
    # any short abbreviation ending in "." or "/" is a title, listed or not
    ("م. محمد الأحمري", ["محمد", "الاحمري"]), ("أ.د. خالد بن سعد العتيبي", ["خالد", "سعد", "العتيبي"]),
    ("د/ فهد القحطاني", ["فهد", "القحطاني"]), ("ل. سعد الغامدي", ["سعد", "الغامدي"]),
    ("Capt. John Smith", ["john", "smith"]), ("Dr.Ahmed Ali", ["ahmed", "ali"]),
    ("Prof. Dr. Sara Lee", ["sara", "lee"]),
    # title words without a dot, several in a row
    ("الأستاذ الدكتور نورة الشهري", ["نوره", "الشهري"]), ("سعادة المستشار هند العمري", ["هند", "العمري"]),
    # only leading titles: a family name that is also a title word stays
    ("معالي الشيخ عبد العزيز آل الشيخ", ["عبدالعزيز", "ال", "الشيخ"]),
    ("علي محمد الأحمري", ["علي", "محمد", "الاحمري"])])  # a real first name is never dropped
def test_name_parts(name, parts):
    from app.arbitrator.service import name_parts

    assert name_parts(name) == parts


@pytest.mark.parametrize("doc, name, found", [
    # titles before the name in the document need no list: the name is looked for anywhere in the text
    ("حضر سعادة اللواء الركن/ تركي بن فيصل الدوسري", "تركي فيصل الدوسري", True),
    ("Signed: H.E. Counsellor Omar Khalid Haddad", "Omar Haddad", True),
    ("أ.د. ﻧﻮرة ﺑﻨﺖ ﺳﻌﺪ اﻟﺸﻬﺮي", "د. نورة عبدالله سعد الشهري", True),  # titles both sides, middle names differ
    ("تركي بن فيصل الدوسري", "فيصل الدوسري", False),  # فيصل is the father's name there
    ("Omar Khalid Haddad", "Khalid Omar Haddad", False)])  # another person (first and father's name swapped)
def test_other_names_and_titles(doc, name, found):
    from app.answer.guards import match_key
    from app.arbitrator.service import find_name

    assert bool(find_name(name, {1: [match_key(doc)]})) is found



# --- isRelevant needs the named person as an arbitrator or tribunal member -----------------------------------------
# An award page with an arbitrator and a party's lawyer
AWARD = "صك حكم تحكيم\nالمحكم الفرد: د. خالد سعد العتيبي\nوكيل المدعي: المحامي فهد ناصر القحطاني"
AWARD_QUOTES = [{"page": 1, "quote": "صك حكم تحكيم"}]


def award_client(arb_client, **kw):
    server = FakeLlmServer(arbitrator_relevance=reply(evidence=AWARD_QUOTES, **kw))
    lines = [(line, 0.9) for line in AWARD.split("\n")]
    return arb_client(engine=FakeEngine(ocr(lines)), nuqta=StubNuqta(AWARD), server=server)[0]


def test_the_arbitrator_named_is_relevant(arb_client):
    c = award_client(arb_client, quote="المحكم الفرد: د. خالد سعد العتيبي")
    body = post(c, name="خالد بن سعد بن محمد العتيبي").json()  # a longer name than the document's
    assert body["isRelevant"] is True and body["status"] == "relevant"
    assert body["nameFound"] is True and body["isArbitrator"] is True and body["confidence"] is not None


def test_a_lawyer_named_is_not_relevant(arb_client):
    c = award_client(arb_client, role="other", quote="وكيل المدعي: المحامي فهد ناصر القحطاني")
    body = post(c, name="فهد القحطاني").json()
    assert body["isRelevant"] is False and body["status"] == "not_relevant"
    assert body["nameFound"] is True and body["isArbitrator"] is False
    assert "not show the named person as an arbitrator" in body["reasonEn"] and "هيئة التحكيم" in body["reasonAr"]
    assert body["confidence"] is None and body["confidenceLevel"] is None  # the model's relevant was overridden
    assert ArbitratorEligibilityResult.model_validate(body).model_dump() == body


def test_a_name_not_in_the_document_is_not_relevant(arb_client):
    body = post(award_client(arb_client, role="not_found", quote="", page=0), name="ناصر الشمري").json()
    assert body["status"] == "not_relevant" and body["nameFound"] is False and body["isArbitrator"] is False
    assert "name sent was not found" in body["reasonEn"] and "لم يُعثر عليه" in body["reasonAr"]


@pytest.mark.parametrize("quote, why", [
    ("وكيل المدعي: المحامي فهد ناصر القحطاني", "no arbitration word"),
    ("المحكم الفرد: المحامي فهد ناصر القحطاني", "not in the document"),
    ("", "no quote")])
def test_the_models_arbitrator_role_is_checked(arb_client, quote, why):
    body = post(award_client(arb_client, role="arbitrator", quote=quote), name="فهد القحطاني").json()
    assert body["isArbitrator"] is False and body["status"] == "not_relevant", why


def test_a_role_quote_on_another_page_is_not_accepted(arb_client):
    body = post(award_client(arb_client, quote="المحكم الفرد: د. خالد سعد العتيبي", page=2),
                name="خالد العتيبي").json()
    assert body["isArbitrator"] is False


def test_the_person_check_never_makes_a_document_relevant(arb_client):
    c = award_client(arb_client, decision="not_relevant", quote="المحكم الفرد: د. خالد سعد العتيبي")
    body = post(c, name="خالد العتيبي").json()
    assert body["isArbitrator"] is True and body["status"] == "not_relevant" and body["isRelevant"] is False
    assert body["confidence"] is not None  # the model's own not_relevant: its confidence as before



# --- A tribunal listed under a heading (reported sample: قرار تحكيم نهائي, the names under غرفة التحكيم) ------------
TRIBUNAL = ("هيئة التحكيم (أ)\nتحكيم في المنازعة رقم (٢٠٢٤/٠٣٨)\nشركة نماء الخليج (المحتكم)\nضد\n"
            "مؤسسة سواعد التشييد (المحتكم ضده)\nقرار تحكيم نهائي\n١٢ مارس ٢٠٢٤\nغرفة التحكيم\n"
            "أ. سامي إبراهيم (رئيساً)\nد. هاني عبدالعزيز (عضواً)\nأ. ماجد سعود (عضواً)\n(توقيع) (توقيع)")


def tribunal_client(arb_client, quote):
    server = FakeLlmServer(arbitrator_relevance=reply(evidence=[{"page": 1, "quote": "قرار تحكيم نهائي"}],
                                                      role="tribunal_member", quote=quote, number="٢٠٢٤/٠٣٨"))
    lines = [(line, 0.9) for line in TRIBUNAL.split("\n")]
    return arb_client(engine=FakeEngine(ocr(lines)), nuqta=StubNuqta(TRIBUNAL), server=server)[0]


@pytest.mark.parametrize("name, quote", [
    ("سامي إبراهيم", "أ. سامي إبراهيم (رئيساً)"),  # the chairman: no arbitration word in his own line
    ("سامي إبراهيم", "أ. سامي إبراهيم"),  # the model quoted the name only: the role is on the same line
    ("ماجد سعود", "أ. ماجد سعود (عضواً)")])  # a member
def test_a_tribunal_listed_under_a_heading_is_relevant(arb_client, name, quote):
    body = post(tribunal_client(arb_client, quote), name=name).json()
    assert body["isRelevant"] is True and body["nameFound"] is True and body["isArbitrator"] is True
    assert body["documentNumber"] == "2024/038"


def test_a_party_on_a_tribunal_page_is_not_relevant(arb_client):
    body = post(tribunal_client(arb_client, "شركة نماء الخليج (المحتكم)"), name="نماء الخليج").json()
    assert body["isArbitrator"] is False and body["status"] == "not_relevant"  # no tribunal role in its line


def test_a_role_word_far_from_any_arbitration_word_is_not_enough():
    from app.arbitrator.service import person_is_arbitrator

    text = "تحكيم\n" + "نص " * 200 + "\nرئيس مجلس الإدارة: سامي إبراهيم"
    pages = [{"page": 1, "text": text, "readings": [{"text": text}], "warnings": []}]
    got = {"personRole": "tribunal_member", "personQuote": "رئيس مجلس الإدارة: سامي إبراهيم", "personPage": 1}
    assert person_is_arbitrator(got, pages) is False



# --- The role stated without the name (reported sample: an appointment letter to its addressee) --------------------
LETTER = ("خطاب تعيين محكم\nرقم القضية التحكيمية: 301/2025\nالسيد المهندس / محمد عبدالله محمد الأحمري المحترم\n"
          "نفيدكم بأنه تم تعيينكم محكمًا منفردًا في النزاع القائم بين شركة الأفق التجريبية وشركة البناء التجريبية، "
          "وذلك وفقًا لاتفاق التحكيم ونظام التحكيم السعودي.\nمدير القضايا: ريم سعد التجريبية")


def letter_client(arb_client, **kw):
    server = FakeLlmServer(arbitrator_relevance=reply(evidence=[{"page": 1, "quote": "خطاب تعيين محكم"}], **kw))
    lines = [(line, 0.9) for line in LETTER.split("\n")]
    return arb_client(engine=FakeEngine(ocr(lines)), nuqta=StubNuqta(LETTER), server=server)[0]


def test_the_addressee_appointed_as_arbitrator_is_relevant(arb_client):
    from app.arbitrator.prompts import RELEVANCE_PROMPT

    # the name is in the address line, the role in the next sentence ("تعيينكم", you): no quote has both
    c = letter_client(arb_client, quote="نفيدكم بأنه تم تعيينكم محكمًا منفردًا", number="301/2025")
    body = post(c, name="محمد عبدالله محمد الأحمري").json()
    assert body["isRelevant"] is True and body["nameFound"] is True and body["isArbitrator"] is True
    assert body["documentNumber"] == "301/2025"
    assert "تعيينكم محكماً" in RELEVANCE_PROMPT  # the model is told a letter's addressee can be the person


def test_the_case_manager_in_the_same_letter_is_not_relevant(arb_client):
    c = letter_client(arb_client, role="other", quote="مدير القضايا: ريم سعد التجريبية")
    body = post(c, name="ريم سعد التجريبية").json()
    assert body["nameFound"] is True and body["isArbitrator"] is False and body["isRelevant"] is False


def test_a_name_line_without_the_role_is_not_enough(arb_client):
    c = letter_client(arb_client, quote="السيد المهندس / محمد عبدالله محمد الأحمري المحترم")
    assert post(c, name="محمد عبدالله محمد الأحمري").json()["isArbitrator"] is False  # no arbitration in the quote


def test_a_name_not_in_the_text_is_never_an_arbitrator(arb_client):
    c = letter_client(arb_client, quote="نفيدكم بأنه تم تعيينكم محكمًا منفردًا")
    body = post(c, name="خالد سعد العتيبي").json()  # the model's quote is fine, but the name is not in the document
    assert body["nameFound"] is False and body["isArbitrator"] is False and body["isRelevant"] is False
