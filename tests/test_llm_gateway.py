"""LLM gateway (/v1/llm): access, what reaches the LLM server, errors, streaming, slots."""

import asyncio
import json
import logging
import time

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from app.api.clients import key_hash
from app.api.main import create_app
from app.api.routes import llm_gateway
from app.config import Settings
from tests.test_api import StubServices, fake_analyze

TOOL_KEY, OTHER_KEY, OPERATOR_KEY = "tool-" + "a" * 32, "other-" + "b" * 32, "operator-" + "c" * 32
CHAT, MODELS = "/v1/llm/chat/completions", "/v1/llm/models"
BODY = {"model": "qwen4", "messages": [{"role": "user", "content": "SECRET_PROMPT"}]}
REPLY = {"choices": [{"message": {"role": "assistant", "content": "SECRET_REPLY"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
EVENTS = [b'data: {"choices": [{"delta": {"content": "a"}}]}\n\n', b'data: {"choices": [{"delta": {"con',
          b'tent": "b"}}]}\n\n', b"data: [DONE]\n\n"]


def bearer(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


class Stream(httpx.AsyncByteStream):
    """Chunks to send; a number is a pause in seconds, an exception is raised."""

    def __init__(self, *steps):
        self.steps, self.closed = steps, False

    async def __aiter__(self):
        for step in self.steps:
            if isinstance(step, (int, float)):
                await asyncio.sleep(step)
            elif isinstance(step, Exception):
                raise step
            else:
                yield step

    async def aclose(self):
        self.closed = True


@pytest.fixture
def gateway(tmp_path):
    opened = []

    def _make(handler=lambda request: httpx.Response(200, json=REPLY), **kw):
        calls: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return handler(request)

        path = tmp_path / "clients.yaml"
        path.write_text(yaml.safe_dump({"clients": {
            "tool": {"name": "Tool", "key_sha256": [key_hash(TOOL_KEY)], "permissions": ["llm.chat", "llm.models"]},
            "other": {"name": "Other", "key_sha256": [key_hash(OTHER_KEY)]}}}), encoding="utf-8")
        s = Settings(**{**dict(_env_file=None, clients_file=str(path), api_keys=OPERATOR_KEY, ocr_warmup=False,
                               upload_dir=tmp_path / "uploads", llm_base_url="http://llm.internal:8000/v1",
                               llm_api_key="SERVER_KEY", llm_text_model="qwen4",
                               llm_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}'), **kw})
        app = create_app(s, services=StubServices(), analyze_fn=fake_analyze,
                         llm_gateway_transport=httpx.MockTransport(record))
        c = TestClient(app)
        c.__enter__()
        opened.append(c)
        return c, calls

    yield _make
    for c in opened:
        c.__exit__(None, None, None)


def free_slots(c) -> int:
    end = time.time() + 5  # the relay task frees the slot just after the last byte
    while c.app.state.llm_gateway.tasks and time.time() < end:
        time.sleep(0.01)
    return c.app.state.llm_gateway.slots._value


def test_only_clients_granted_the_permission_get_in(gateway):
    c, calls = gateway()
    assert c.post(CHAT, json=BODY).status_code == 401
    assert c.post(CHAT, json=BODY, headers=bearer("wrong")).status_code == 401
    assert c.post(CHAT, json=BODY, headers={"Authorization": f"Basic {TOOL_KEY}"}).status_code == 401
    for r in (c.post(CHAT, json=BODY, headers=bearer(OTHER_KEY)), c.get(MODELS, headers=bearer(OTHER_KEY))):
        assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden"  # a legacy client: scopes only
    assert calls == []
    assert c.post(CHAT, json=BODY, headers=bearer(TOOL_KEY)).status_code == 200
    assert c.post(CHAT, json=BODY, headers=bearer(OPERATOR_KEY)).status_code == 200  # an API_KEYS entry
    assert c.post(CHAT, json=BODY, headers={"X-Api-Key": TOOL_KEY}).status_code == 200


def test_bearer_keys_work_on_the_gateway_only(gateway):
    c, _ = gateway()
    assert c.get("/v1/jobs/abc", headers=bearer(OPERATOR_KEY)).status_code == 401
    assert c.get("/v1/jobs/abc", headers={"X-Api-Key": OPERATOR_KEY}).status_code == 404


def test_on_by_default_and_can_be_switched_off(gateway):
    assert Settings(_env_file=None).llm_gateway_enabled is True
    for off in ({"llm_gateway_enabled": False}, {"llm_enabled": False}):
        c, calls = gateway(**off)
        for r in (c.post(CHAT, json=BODY, headers=bearer(TOOL_KEY)), c.get(MODELS, headers=bearer(TOOL_KEY))):
            assert r.status_code == 503 and r.json()["error"]["code"] == "api_disabled"
        assert calls == []


def test_forwards_the_call_with_the_servers_key(gateway):
    c, calls = gateway()
    tools = [{"type": "function", "function": {"name": "scan", "description": "", "parameters": {}}}]
    r = c.post(CHAT, json={**BODY, "tools": tools}, headers={**bearer(TOOL_KEY), "Cookie": "a=b"})
    assert r.json() == REPLY
    [sent] = calls
    assert str(sent.url) == "http://llm.internal:8000/v1/chat/completions"
    assert sent.headers["Authorization"] == "Bearer SERVER_KEY"
    assert TOOL_KEY not in str(sent.headers.raw) and "cookie" not in sent.headers
    assert json.loads(sent.content) == {**BODY, "tools": tools, "chat_template_kwargs": {"enable_thinking": False}}
    # what the caller sends wins over LLM_EXTRA_BODY
    think = {"chat_template_kwargs": {"enable_thinking": True}}
    c.post(CHAT, json={**BODY, **think}, headers=bearer(TOOL_KEY))
    assert json.loads(calls[1].content)["chat_template_kwargs"] == {"enable_thinking": True}
    assert free_slots(c) == 4


@pytest.mark.parametrize("content", [b"", b"not json", b"[]", b"[" * 200_000, b'{"messages": []}',
                                     json.dumps({**BODY, "model": "other-model"}).encode()])
def test_unusable_body_never_reaches_the_server(gateway, content):
    c, calls = gateway()
    r = c.post(CHAT, content=content, headers=bearer(TOOL_KEY))
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request" and calls == []


def test_models_lists_only_the_text_model(gateway):
    data = {"data": [{"id": "qwen4", "object": "model", "max_model_len": 131072, "root": "/models/private-path"},
                     {"id": "another"}]}
    c, _ = gateway(lambda request: httpx.Response(200, json=data))
    r = c.get(MODELS, headers=bearer(TOOL_KEY))
    assert r.json() == {"object": "list", "data": [{"id": "qwen4", "object": "model", "max_model_len": 131072}]}


def test_server_errors(gateway):
    replies = [httpx.Response(400, json={"error": {"message": '"auto" tool choice requires --tool-call-parser'}}),
               httpx.Response(400, json={"message": "maximum context length is 32768 tokens"}),
               httpx.Response(401, json={"error": "SERVER_DETAIL"}), httpx.Response(500, text="SERVER_DETAIL")]
    c, _ = gateway(lambda request: replies.pop(0))
    for stream, status, code, text in ((True, 400, "invalid_request", "--tool-call-parser"),
                                       (False, 400, "invalid_request", "maximum context length"),
                                       (True, 503, "llm_unavailable", ""), (False, 503, "llm_unavailable", "")):
        r = c.post(CHAT, json={**BODY, "stream": stream}, headers=bearer(TOOL_KEY))
        assert r.status_code == status and r.json()["error"]["code"] == code
        assert text in r.json()["error"]["message"] and "SERVER_DETAIL" not in r.text
    assert free_slots(c) == 4


def test_unreachable_server(gateway):
    def down(request):
        raise httpx.ConnectError("llm.internal refused")

    c, _ = gateway(down)
    for r in (c.post(CHAT, json=BODY, headers=bearer(TOOL_KEY)), c.get(MODELS, headers=bearer(TOOL_KEY))):
        assert r.status_code == 503 and r.json()["error"]["code"] == "llm_unavailable"
        assert "llm.internal" not in r.text
    assert free_slots(c) == 4


def test_stream_is_passed_on_unchanged(gateway):
    body = Stream(*EVENTS)
    c, _ = gateway(lambda request: httpx.Response(200, stream=body))
    r = c.post(CHAT, json={**BODY, "stream": True}, headers=bearer(TOOL_KEY))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.content == b"".join(EVENTS)
    assert free_slots(c) == 4 and body.closed


def test_keep_alive_only_between_events(gateway, monkeypatch):
    monkeypatch.setattr(llm_gateway, "KEEPALIVE_S", 0.05)
    c, _ = gateway(lambda request: httpx.Response(200, stream=Stream(0.2, EVENTS[0], EVENTS[1], 0.2, *EVENTS[2:])))
    r = c.post(CHAT, json={**BODY, "stream": True}, headers=bearer(TOOL_KEY))
    ping = b": keep-alive\n\n"
    assert r.content.startswith(ping) and r.content.replace(ping, b"") == b"".join(EVENTS)
    assert EVENTS[1] + EVENTS[2] in r.content  # the pause inside an event stayed silent


@pytest.mark.parametrize("before", [EVENTS[:1], EVENTS[:2]])
def test_a_reply_cut_by_the_server_ends_with_an_error_event(gateway, before):
    c, _ = gateway(lambda request: httpx.Response(200, stream=Stream(*before, httpx.ReadError("gone"))))
    r = c.post(CHAT, json={**BODY, "stream": True}, headers=bearer(TOOL_KEY))
    last = r.text.rstrip("\n").split("\n\n")[-1]
    assert json.loads(last.removeprefix("data: "))["error"]["code"] == 503 and "[DONE]" not in r.text
    assert free_slots(c) == 4


def test_busy_when_every_slot_is_taken(gateway, monkeypatch):
    monkeypatch.setattr(llm_gateway, "SLOT_WAIT_S", 0.05)
    c, calls = gateway(llm_gateway_max_concurrent=1)
    c.portal.call(c.app.state.llm_gateway.slots.acquire)
    r = c.post(CHAT, json=BODY, headers=bearer(TOOL_KEY))
    assert r.status_code == 503 and r.json()["error"]["code"] == "busy" and "Retry-After" in r.headers
    assert calls == []
    c.portal.call(c.app.state.llm_gateway.slots.release)
    assert c.post(CHAT, json=BODY, headers=bearer(TOOL_KEY)).status_code == 200


def test_a_client_that_never_reads_frees_its_slot(gateway, monkeypatch):
    monkeypatch.setattr(llm_gateway, "CLIENT_STALL_S", 0.05)
    c, _ = gateway()
    gw, body, ended = c.app.state.llm_gateway, Stream(*[b"data: x\n\n"] * 200), []

    async def abandon():
        resp = httpx.Response(200, stream=body, request=httpx.Request("POST", "http://llm"))
        llm_gateway._relay(gw, resp, lambda status, size: ended.append(status))
        await asyncio.sleep(0.3)

    c.portal.call(abandon)
    assert ended == ["client_gone"] and body.closed and not gw.tasks


def test_nothing_from_the_conversation_is_logged(gateway, caplog):
    caplog.set_level(logging.DEBUG)
    c, _ = gateway()
    c.post(CHAT, json=BODY, headers=bearer(TOOL_KEY))
    assert "llm gateway finished client=tool status=done" in caplog.text
    for secret in ("SECRET_PROMPT", "SECRET_REPLY", TOOL_KEY, "SERVER_KEY"):
        assert secret not in caplog.text


def test_not_part_of_the_public_contract(gateway):
    c, _ = gateway()
    assert not [p for p in c.app.openapi()["paths"] if p.startswith("/v1/llm")]


def test_the_dashboard_switch_is_live(gateway):
    from app.admin.managed_config import EDITABLE

    assert EDITABLE["llm_gateway_enabled"][1] == "live"
    c, _ = gateway(llm_gateway_enabled=False)
    assert c.post(CHAT, json=BODY, headers=bearer(TOOL_KEY)).status_code == 503
    c.app.state.settings.llm_gateway_enabled = True  # what applying a dashboard version does
    assert c.post(CHAT, json=BODY, headers=bearer(TOOL_KEY)).status_code == 200
