"""OCR on a hosted layout service (OCR_BACKEND=remote): Azm-OCR's services/layout, PP-OCRv5 on a GPU node.

Calls follow Azm-OCR (src/ocr_service/infrastructure/clients/layout_client.py and recognizers.py):
- POST {url}/analyze, multipart field "image" (PNG) -> {"width", "height", "regions": [{"type", "bbox", "order",
  "lines": [[x1, y1, x2, y2], ...], "cells"}], "timings_ms"}; lines outside every region come back as one extra region.
  Retried on HTTP 5xx and connection failures, never on timeouts (the service runs one prediction at a time, so a
  timed-out call may still hold it) and never on 4xx.
- POST {url}/recognize, multipart field "image" (one line crop, PNG) -> {"text", "score"}: the Arabic and the English
  PP-OCRv5 recognizer read the crop and the higher score wins. Not retried.
- GET {url}/health.
No authentication (the service has none).

Same output as the local engine (`OcrOutput`), with two differences: a line holding Arabic AND Latin text keeps only
one script (local combines both readings, app/ocr/merge.py), and boxes are axis-aligned rectangles. Never logs
document text: only counts, timings and error types.
"""

import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import httpx
import numpy as np

from app.config import Settings
from app.ocr.engine import OcrOutput, line_items
from app.ocr.merge import Box, page_text_and_confidence
from app.ocr.preprocess import preprocess_with_transform

log = logging.getLogger(__name__)

HEALTH_CACHE_S = 5.0  # health endpoints and /metrics are polled often: one call to the service per this many seconds


class OcrUnavailable(RuntimeError):
    """The remote OCR service can't be used. The message is safe for API clients: never document content."""

    code = "ocr_unavailable"


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OcrUnavailable("could not encode the page image")
    return buf.tobytes()


def _rect(box) -> tuple[int, int, int, int] | None:
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    except (TypeError, ValueError):
        return None
    return x1, y1, x2, y2


class RemoteOcrEngine:
    """The `OcrPool` interface (recognize / load / stats / size) over HTTP. Thread-safe: pages of one PDF run at once
    (`size` = OCR_ENGINES), and at most OCR_REMOTE_CONCURRENCY line crops are in flight in total."""

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep, jitter=lambda cap: random.uniform(0, cap)):
        if not settings.ocr_remote_url:
            raise ValueError("OCR_BACKEND=remote needs OCR_REMOTE_URL")
        self.s = settings
        self.size = max(1, settings.ocr_engines)
        conns = self.size * max(1, settings.ocr_remote_concurrency) + 2
        self.http = httpx.Client(base_url=settings.ocr_remote_url.rstrip("/"), timeout=settings.ocr_remote_timeout_s,
                                 transport=transport, limits=httpx.Limits(max_connections=conns))
        self._rec_pool = ThreadPoolExecutor(max(1, settings.ocr_remote_concurrency), thread_name_prefix="ocr-remote")
        self._sleep, self._jitter = sleep, jitter
        self._busy = 0
        self._lock = threading.Lock()
        self.device = "remote"

    def close(self) -> None:
        self._rec_pool.shutdown(wait=False)
        self.http.close()

    def load(self) -> "RemoteOcrEngine":  # the service holds the models
        return self

    @property
    def loaded(self) -> bool:
        return True

    def stats(self) -> dict:
        return {"engines": self.size, "loaded": self.size, "busy": self._busy, "cpuThreads": None,
                "device": "remote", "parallelRec": None, "backend": "remote",
                "concurrency": self.s.ocr_remote_concurrency}

    # --- HTTP -------------------------------------------------------------------------------------------------------
    def _post_image(self, path: str, png: bytes, retries: int) -> dict:
        attempt = 0
        while True:
            try:
                r = self.http.post(path, files={"image": ("image.png", png, "image/png")})
                r.raise_for_status()
                return r.json()
            except httpx.TimeoutException as e:
                raise OcrUnavailable(f"OCR service timed out ({path})") from e
            except (httpx.HTTPStatusError, httpx.TransportError) as e:
                status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
                if (status is not None and status < 500) or attempt >= retries:
                    raise OcrUnavailable(f"OCR service failed ({path}: {status or type(e).__name__})") from e
                log.warning("ocr remote %s attempt %d failed (%s), retrying", path, attempt + 1,
                            status or type(e).__name__)
                self._sleep(self._jitter(1.5 * 2 ** attempt))
                attempt += 1
            except ValueError as e:  # not JSON
                raise OcrUnavailable(f"OCR service returned an invalid answer ({path})") from e

    def _read_line(self, crop: np.ndarray) -> tuple[str, float]:
        body = self._post_image("/recognize", _png(crop), 0)
        try:
            return str(body["text"]).strip(), float(body.get("score") or 0.0)
        except (KeyError, TypeError, ValueError) as e:
            raise OcrUnavailable("OCR service returned an invalid answer (/recognize)") from e

    # --- OCR --------------------------------------------------------------------------------------------------------
    def recognize(self, img: np.ndarray) -> OcrOutput:
        """OCR one BGR image. Raises OcrUnavailable."""
        with self._lock:
            self._busy += 1
        try:
            return self._recognize(img)
        finally:
            with self._lock:
                self._busy -= 1

    def _recognize(self, img: np.ndarray) -> OcrOutput:
        t0 = time.perf_counter()
        height, width = img.shape[:2]
        scale = 1.0
        if max(height, width) > self.s.ocr_max_side:
            scale = self.s.ocr_max_side / max(height, width)
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        affine = None
        if self.s.ocr_preprocess:
            img, affine = preprocess_with_transform(img)
        h, w = img.shape[:2]

        layout = self._post_image("/analyze", _png(img), max(0, self.s.ocr_remote_retries))
        try:
            raw = [line for region in layout["regions"] for line in region.get("lines") or []]
        except (KeyError, TypeError, AttributeError) as e:
            raise OcrUnavailable("OCR service returned an invalid answer (/analyze)") from e

        rects, crops = [], []
        for line in raw:
            rect = _rect(line) if isinstance(line, (list, tuple)) and len(line) == 4 else None
            if rect is None:
                continue
            x1, y1, x2, y2 = max(0, rect[0]), max(0, rect[1]), min(w, rect[2]), min(h, rect[3])
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crop = img[y1:y2, x1:x2]
            if (y2 - y1) / (x2 - x1) >= 1.5:  # vertical text box, as the local engine does
                crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
            rects.append((x1, y1, x2, y2))
            crops.append(np.ascontiguousarray(crop))
        if not crops:
            return OcrOutput("", None, [], [], width, height)

        readings = list(self._rec_pool.map(self._read_line, crops))
        boxes = [Box([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], text, score)
                 for (x1, y1, x2, y2), (text, score) in zip(rects, readings)
                 if text and score >= self.s.ocr_min_score]
        text, conf = page_text_and_confidence(boxes)
        log.info("ocr remote lines=%d kept=%d ms=%d", len(crops), len(boxes), round((time.perf_counter() - t0) * 1000))
        return OcrOutput(text, conf, boxes, line_items(boxes, scale, affine, width, height), width, height,
                         detected=len(crops))


_health: dict[str, tuple[float, bool]] = {}
_health_lock = threading.Lock()


def remote_healthy(settings: Settings, transport: httpx.BaseTransport | None = None) -> bool:
    """GET {OCR_REMOTE_URL}/health answers 2xx (cached HEALTH_CACHE_S)."""
    url = settings.ocr_remote_url.rstrip("/")
    if not url:
        return False
    now = time.monotonic()
    with _health_lock:
        hit = _health.get(url)
        if hit and now - hit[0] < HEALTH_CACHE_S:
            return hit[1]
    try:
        with httpx.Client(timeout=3, transport=transport) as c:
            ok = c.get(url + "/health").is_success
    except httpx.HTTPError:
        ok = False
    with _health_lock:
        _health[url] = (now, ok)
    return ok
