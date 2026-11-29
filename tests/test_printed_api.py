"""POST /v1/printed/extract-and-answer over the API: an async job like /v1/extract-and-answer, with the real pipeline
and fakes for PaddleOCR, Nuqta and the LLM (tests/fakes_printed.py)."""

import pytest

from app.pipeline import analyze
from tests.fakes_answer import PRINTED, FakeEngine, FakeLlmServer, ocr, question_count
from tests.fakes_printed import ARABIC, DOWN, StubNuqta, page_png, printed_services
from tests.test_api import (  # noqa: F401 - fixtures
    KEY,
    H,
    events_of,
    make_client,
    make_settings,
    recording,
    wait_done,
)

URL = "/v1/printed/extract-and-answer"


def ask(client, data=None, questions=(), headers=H, **form):
    fields = {name: str(v) for name, v in form.items()}
    if questions:
        fields["questions"] = list(questions)
    return client.post(URL, files={"file": ("contract.png", data or page_png(), "application/octet-stream")},
                       data=fields, headers=headers)


def qa(user):
    return {"answers": [{"index": i + 1, "found": True, "answer": "4471",
                         "citations": [{"page": 1, "quote": "عقد إيجار رقم ٤٤٧١"}]}
                        for i in range(question_count(user))]}


@pytest.fixture
def printed_client(make_client, tmp_path):  # noqa: F811 - the fixture from tests.test_api
    def _make(engine=None, nuqta=None, server=None, analyze_fn=analyze, **settings_kw):
        s = make_settings(tmp_path, **settings_kw)
        svc = printed_services(s, engine or FakeEngine(ocr(ARABIC)), server or FakeLlmServer(document_qa=qa), nuqta)
        return make_client(analyze_fn=analyze_fn, services=svc, **settings_kw)
    return _make


def test_job_with_questions(printed_client):
    c, _ = printed_client()
    r = ask(c, questions=["ما رقم العقد؟"])
    assert r.status_code == 202
    job = wait_done(c, r.json()["jobId"])
    assert job["status"] == "done"
    page = job["pages"][0]
    assert page["engine"] == "nuqta" and page["route"]["language"] == "ar" and page["agreement"]["normalized"] == 1.0
    assert job["answers"][0]["citations"][0]["verified"] is True
    assert job["correction"]["status"] == "skipped" and job["processing"]["printed"]["name"]
    assert "idDetection" not in job


def test_typed_models_return_the_json_unchanged(printed_client):
    """The response models must not drop, rename, null or add a field (crosscheck items with bbox, agreement)."""
    rec = recording(analyze)
    c, _ = printed_client(analyze_fn=rec, nuqta=StubNuqta("عقد إيجار رقم ٤٤٧٢\nيلتزم المستأجر بدفع الإيجار"))
    job = wait_done(c, ask(c, questions=["Q?"], includeBoxes="true").json()["jobId"])
    assert job["status"] == "done", job.get("error")
    assert any(it.get("bbox") for it in job["review"])
    assert {k: v for k, v in job.items() if k not in ("jobId", "status")} == rec.seen[-1]
    c2, _ = printed_client(analyze_fn=rec, engine=FakeEngine(ocr(PRINTED)), nuqta=StubNuqta(error=DOWN))
    job = wait_done(c2, ask(c2).json()["jobId"])
    assert {k: v for k, v in job.items() if k not in ("jobId", "status")} == rec.seen[-1]


def test_fallback_and_failure(printed_client):
    c, _ = printed_client(nuqta=StubNuqta(error=DOWN))
    job = wait_done(c, ask(c).json()["jobId"])
    assert job["status"] == "done" and job["pages"][0]["warnings"] == ["printed_ar_unavailable"]
    c, _ = printed_client(nuqta=StubNuqta(error=DOWN), printed_ar_fallback="fail")
    job = wait_done(c, ask(c).json()["jobId"])
    assert job["status"] == "failed" and job["error"]["code"] == "printed_ar_unavailable"


@pytest.mark.parametrize("form,questions,message", [
    ({"lang": "fr"}, (), "lang must be one of"),
    ({}, ["x" * 501], "at most 500 characters"),
    ({}, [f"q{i}" for i in range(11)], "at most 10 questions"),
])
def test_invalid_requests_are_422(printed_client, form, questions, message):
    c, _ = printed_client()
    r = ask(c, questions=questions, **form)
    assert r.status_code == 422 and message in r.json()["error"]["message"]


@pytest.mark.parametrize("kw", [{"printed_ar_enabled": False}, {"answer_enabled": False}])
def test_disabled_is_503(printed_client, kw):
    c, _ = printed_client(**kw)
    r = ask(c)
    assert r.status_code == 503 and r.json()["error"]["code"] == "printed_unavailable"


def test_options_reach_the_job(printed_client):
    c, _ = printed_client()
    job_id = ask(c, questions=[" ما رقم العقد؟ "], lang="ar", correct="true", crossCheck="false").json()["jobId"]
    job = c.app.state.store.get(job_id)
    assert job.options == {"task": "printed_extract_and_answer",
                           "answer": {"questions": ["ما رقم العقد؟"], "correct": True, "lang": "ar",
                                      "crossCheck": False}}
    received = next(e for e in events_of(c, job_id=job_id) if e["event"] == "job.received")
    assert received["data"]["endpoint"] == "printed-extract-and-answer" and received["data"]["lang"] == "ar"
    assert "رقم العقد" not in str(received)  # counts only, never the questions
    assert wait_done(c, job_id)["status"] == "done"


def test_health_and_openapi(printed_client):
    c, _ = printed_client()
    assert c.get("/health/printed").json()["enabled"] is True
    op = c.get("/openapi.json").json()["paths"][URL]["post"]
    assert op["tags"] == ["experimental"] and "202" in op["responses"]


def test_scope(printed_client):
    c, _ = printed_client()
    assert ask(c, headers={"X-Api-Key": "wrong"}).status_code == 401
    assert ask(c, headers={"X-Api-Key": KEY}).status_code == 202


@pytest.mark.parametrize("sent,expected", [
    # Swagger UI (/docs) joins a list into one comma-separated value: seen on the server, only the first was answered
    (["ما هو رقم الهوية,ما هو رقم السند,ما هي مدينة الوفاء"],
     ["ما هو رقم الهوية", "ما هو رقم السند", "ما هي مدينة الوفاء"]),
    (['["ما هو المبلغ؟", "Is 1,300 the amount, or not?"]'], ["ما هو المبلغ؟", "Is 1,300 the amount, or not?"]),
    (["هل المبلغ 1,300 ريال؟"], ["هل المبلغ 1,300 ريال؟"]),  # a comma inside a number never splits
    (["ما اسم الدائن، ورقمه الموحد؟"], ["ما اسم الدائن، ورقمه الموحد؟"]),  # nor an Arabic comma
    (["What is the name, please?", "ID?"], ["What is the name, please?", "ID?"]),  # repeated fields: as sent
])
def test_questions_in_every_form(printed_client, sent, expected):
    c, _ = printed_client()
    job_id = ask(c, questions=sent).json()["jobId"]
    assert c.app.state.store.get(job_id).options["answer"]["questions"] == expected
    job = wait_done(c, job_id)
    assert [a["question"] for a in job["answers"]] == expected


def test_a_broken_json_list_is_422(printed_client):
    c, _ = printed_client()
    r = ask(c, questions=['["unclosed'])
    assert r.status_code == 422 and "JSON list" in r.json()["error"]["message"]
