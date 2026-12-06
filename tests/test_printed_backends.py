"""The Nuqta backends without a model: input size, the vLLM request, error mapping, configuration checks."""

import base64
import json

import cv2
import httpx
import numpy as np
import pytest

from app.config import ConfigError, Settings
from app.printed import PrintedService, PrintedUnavailable
from app.printed.backends import PROMPTS, OpenAIBackend, TransformersBackend, pick_dtype, prepare
from tests.fakes_printed import StubNuqta

S = Settings(_env_file=None)


@pytest.mark.parametrize("shape,expected", [
    ((3508, 2480), 2_400_000),  # A4 at 300 DPI: down to the 2.4 MP training size
    ((1170, 827), 2_400_000),  # A4 at 100 DPI: up to it
    ((60, 900), 60 * 900),  # a text line crop (aspect > 2): kept
    ((200, 300), 200 * 300),  # a small crop (short side < 450): kept
    ((800, 4000), 2_400_000),  # a long strip above the cap: capped
])
def test_prepare_follows_the_model_card(shape, expected):
    out = prepare(np.full((*shape, 3), 255, np.uint8), 2_400_000)
    h, w = out.shape[:2]
    assert abs(h * w - expected) / expected < 0.01
    assert abs(w / h - shape[1] / shape[0]) < 0.01  # aspect ratio kept


def test_openai_request_is_greedy_without_thinking_and_lossless():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "نص"}, "finish_reason": "length"}],
                                         "usage": {"completion_tokens": 8192}})

    b = OpenAIBackend(S, transport=httpx.MockTransport(handler))
    img = np.full((40, 60, 3), 255, np.uint8)
    out = b.transcribe(img)
    assert out.text == "نص" and out.finish_reason == "length" and out.tokens == 8192
    assert seen["model"] == "nuqta-4b" and seen["temperature"] == 0 and seen["max_tokens"] == 8192
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen["top_p"] == 1 and seen["top_k"] == 1  # as Azm-OCR calls the hosted Nuqta
    image, prompt = seen["messages"][0]["content"]
    assert prompt == {"type": "text", "text": PROMPTS["as-written"]}
    url = image["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(decoded, img)  # PNG: not a pixel changed


@pytest.mark.parametrize("content,expected", [
    ("<think>\n\n</think>\n\nنص", "نص"),  # empty block the template may still open
    ("<think>reasoning about the page</think>نص", "نص"),
    ("<think>cut off at max_tokens", ""),  # unclosed: all of it is reasoning
    ("نص <think>x</think>", "نص <think>x</think>"),  # only a LEADING block is removed
])
def test_openai_strips_a_leading_think_block(content, expected):
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    assert OpenAIBackend(S, transport=httpx.MockTransport(handler)).transcribe(
        np.full((40, 60, 3), 255, np.uint8)).text == expected


def test_openai_failures_are_unavailable_without_content():
    def handler(request):
        return httpx.Response(500, text="secret document text")

    b = OpenAIBackend(S, transport=httpx.MockTransport(handler))
    with pytest.raises(PrintedUnavailable) as e:
        b.transcribe(np.full((40, 60, 3), 255, np.uint8))
    assert "secret" not in str(e.value) and e.value.code == "printed_ar_unavailable"


def test_openai_status():
    def handler(request):
        return httpx.Response(200, json={"data": [{"id": "nuqta-4b"}]})

    b = OpenAIBackend(S, transport=httpx.MockTransport(handler))
    assert b.status() == {"backend": "openai", "reachable": True, "modelServed": True}
    assert b.info()["revision"] == S.printed_ar_revision


def test_transformers_load_errors_never_leak():
    def boom(s):
        raise RuntimeError("CUDA out of memory with document text")

    b = TransformersBackend(S, loader=boom)
    with pytest.raises(PrintedUnavailable) as e:
        b.load()
    assert "document" not in str(e.value) and b.status()["error"] == str(e.value)


@pytest.mark.parametrize("setting,device,bf16,dtype", [
    ("auto", "cuda", True, "bfloat16"),  # L4
    ("auto", "cuda", False, "float16"),  # T4
    ("auto", "cpu", False, "float32"),
    ("float16", "cuda", True, "float16"),
])
def test_dtype(setting, device, bf16, dtype):
    assert pick_dtype(setting, device, bf16) == dtype


def test_service_guards_flag_truncation_and_loops():
    svc = PrintedService(S, backend=StubNuqta("المادة الأولى\n" + "تم الاتفاق تم الاتفاق " * 20, finish="length"))
    out = svc.read(np.full((40, 60, 3), 255, np.uint8))
    assert out["warnings"] == ["truncated", "repetition_loop"]


def test_disabled_service_reads_nothing():
    svc = PrintedService(S.model_copy(update={"printed_ar_enabled": False}))
    assert svc.backend is None and svc.status() == {"enabled": False}
    with pytest.raises(PrintedUnavailable):
        svc.read(np.full((40, 60, 3), 255, np.uint8))


def test_invalid_configuration_refuses_to_start():
    with pytest.raises(ConfigError, match="PRINTED_AR_BASE_URL"):
        PrintedService(S.model_copy(update={"printed_ar_base_url": ""}))
    with pytest.raises(ConfigError, match="PRINTED_LINE_AGREE_MIN"):
        PrintedService(S.model_copy(update={"printed_line_agree_min": 1.5}))


def test_every_llm_call_has_the_fixed_seed():
    import httpx as _httpx

    from app.detection.llm import LlmClient
    seen = {}

    def handler(request):
        if request.url.path.endswith("/models"):
            return _httpx.Response(200, json={"data": []})
        seen.update(json.loads(request.content))
        return _httpx.Response(200, json={"choices": [{"message": {"content": "{\"a\": 1}"}, "finish_reason": "stop"}]})

    LlmClient(S, transport=_httpx.MockTransport(handler)).chat_json("m", "sys", "user", {"type": "object"}, "x", 5, 50,
                                                                    lambda d: d)
    assert seen["seed"] == 42 and seen["temperature"] == 0
