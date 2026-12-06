"""OCR_BACKEND=remote against a fake layout service (Azm-OCR services/layout: /analyze, /recognize, /health)."""

import logging

import cv2
import httpx
import numpy as np
import pytest

from app.config import Settings
from app.ocr import make_ocr, ocr_ready
from app.ocr import remote as remote_mod
from app.ocr.engine import OcrPool
from app.ocr.remote import OcrUnavailable, RemoteOcrEngine, remote_healthy

S = Settings(_env_file=None, ocr_backend="remote", ocr_remote_url="http://layout:8081", ocr_min_score=0.5)

# Two lines on one row (right one first in reading order for Arabic), one line below, one too small to crop.
LINES = [[300, 10, 380, 40], [100, 10, 280, 40], [100, 60, 380, 90], [5, 5, 7, 7]]
# Recognitions by crop width (the fake can't see text): width -> (text, score)
READS = {80: ("الاسم", 0.98), 180: ("سامي", 0.9), 280: ("Name SAMPLE", 0.4)}


def fake(calls: list, analyze_status: list | None = None):
    statuses = list(analyze_status or [])

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert "authorization" not in request.headers  # the service has no auth
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        assert b'name="image"' in request.content and b"image/png" in request.content
        png = request.content.split(b"\r\n\r\n", 1)[1]
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        if request.url.path == "/analyze":
            if statuses:
                return httpx.Response(statuses.pop(0))
            h, w = img.shape[:2]
            return httpx.Response(200, json={"width": w, "height": h, "timings_ms": {}, "regions": [
                {"type": "text", "bbox": [0, 0, w, 50], "order": 0, "lines": LINES[:2], "cells": []},
                {"type": "text", "bbox": [0, 50, w, 100], "order": 1, "lines": LINES[2:], "cells": []}]})
        text, score = READS[img.shape[1]]
        return httpx.Response(200, json={"text": text, "score": score})

    return httpx.MockTransport(handler)


def engine(calls, **kw) -> RemoteOcrEngine:
    return RemoteOcrEngine(S, transport=fake(calls, **kw), sleep=lambda s: None, jitter=lambda cap: 0)


def test_lines_read_remotely_give_the_local_output_shape():
    calls = []
    out = engine(calls).recognize(np.full((100, 400, 3), 255, np.uint8))
    assert calls.count("/analyze") == 1 and calls.count("/recognize") == 3  # the 2x2 box is not sent
    assert out.detected == 3
    # the low-score line (0.4 < OCR_MIN_SCORE) is dropped; RTL line ordered right to left
    assert out.text == "الاسم سامي"
    assert [b.text for b in out.boxes] == ["الاسم", "سامي"]
    assert out.width == 400 and out.height == 100
    assert out.lines[0]["text"] == "الاسم سامي" and out.lines[0]["bbox"] == [0.25, 0.1, 0.95, 0.4]
    assert out.confidence == round((0.98 * 5 + 0.9 * 4) / 9, 4)


def test_downscaled_page_maps_boxes_back_to_the_input_size():
    calls = []
    s = S.model_copy(update={"ocr_max_side": 400})
    e = RemoteOcrEngine(s, transport=fake(calls))
    out = e.recognize(np.full((200, 800, 3), 255, np.uint8))  # sent at 400x100
    assert out.width == 800 and out.height == 200
    assert out.lines[0]["bbox"] == [0.25, 0.1, 0.95, 0.4]  # normalized: same as at full size


def test_empty_page():
    def handler(request):
        return httpx.Response(200, json={"width": 10, "height": 10, "regions": []})

    out = RemoteOcrEngine(S, transport=httpx.MockTransport(handler)).recognize(np.full((10, 10, 3), 255, np.uint8))
    assert out.text == "" and out.confidence is None and out.boxes == []


def test_analyze_retried_on_5xx_then_succeeds():
    calls = []
    out = engine(calls, analyze_status=[503, 502]).recognize(np.full((100, 400, 3), 255, np.uint8))
    assert calls.count("/analyze") == 3 and out.text


@pytest.mark.parametrize("statuses", [[503, 503, 503], [400]])
def test_analyze_failure_is_ocr_unavailable_without_content(statuses):
    calls = []
    with pytest.raises(OcrUnavailable) as e:
        engine(calls, analyze_status=statuses).recognize(np.full((100, 400, 3), 255, np.uint8))
    assert e.value.code == "ocr_unavailable"
    assert calls.count("/analyze") == (3 if statuses[0] == 503 else 1)  # 4xx never retried


def test_timeout_not_retried():
    calls = []

    def handler(request):
        calls.append(request.url.path)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(OcrUnavailable, match="timed out"):
        RemoteOcrEngine(S, transport=httpx.MockTransport(handler)).recognize(np.full((50, 50, 3), 255, np.uint8))
    assert calls == ["/analyze"]


def test_recognize_failure_fails_the_page():
    def handler(request):
        if request.url.path == "/analyze":
            return httpx.Response(200, json={"width": 400, "height": 100, "regions": [
                {"type": "text", "bbox": [0, 0, 400, 100], "order": 0, "lines": [[10, 10, 200, 40]]}]})
        return httpx.Response(500, text="secret document text")

    with pytest.raises(OcrUnavailable) as e:
        RemoteOcrEngine(S, transport=httpx.MockTransport(handler)).recognize(np.full((100, 400, 3), 255, np.uint8))
    assert "secret" not in str(e.value)


def test_text_never_logged(caplog):
    caplog.set_level(logging.DEBUG)
    engine([]).recognize(np.full((100, 400, 3), 255, np.uint8))
    assert "الاسم" not in caplog.text and "SAMPLE" not in caplog.text


def test_factory_and_readiness(monkeypatch):
    assert isinstance(make_ocr(Settings(_env_file=None)), OcrPool)
    assert isinstance(make_ocr(S), RemoteOcrEngine)
    with pytest.raises(ValueError, match="OCR_REMOTE_URL"):
        RemoteOcrEngine(Settings(_env_file=None, ocr_backend="remote"))

    monkeypatch.setattr(remote_mod, "_health", {})
    assert remote_healthy(S, transport=fake([])) is True
    monkeypatch.setattr(remote_mod, "_health", {})
    down = httpx.MockTransport(lambda r: httpx.Response(503))
    assert remote_healthy(S, transport=down) is False
    monkeypatch.setattr(remote_mod, "remote_healthy", lambda s: True)
    assert ocr_ready(S) is True


def test_stats_for_the_dashboard():
    st = engine([]).stats()
    assert st["backend"] == "remote" and st["device"] == "remote" and st["busy"] == 0
