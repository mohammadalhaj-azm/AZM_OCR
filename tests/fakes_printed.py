"""Fakes for the printed extract-and-answer tests: a stub Nuqta backend, plus the PaddleOCR / LLM fakes of
tests/fakes_answer.py. No model is loaded."""

import io

import numpy as np
from PIL import Image

from app.config import Settings
from app.printed import PrintedService, PrintedUnavailable
from app.printed.backends import PrintedOutput
from tests.fakes_answer import FakeEngine, FakeLlmServer, services

# PaddleOCR's reading of a printed Arabic contract page (with its usual Western digits)
ARABIC = [("عقد إيجار رقم 4471", 0.95), ("المبلغ 1250 ريال سعودي", 0.93), ("يلتزم المستأجر بدفع الإيجار", 0.94)]
# Nuqta's reading of the same page: the same text, with the digits as printed (Arabic-Indic) and tashkeel
NUQTA_SAME = "عَقْد إيجار رقم ٤٤٧١\nالمبلغ ١٢٥٠ ريال سعودي\nيلتزم المستأجر بدفع الإيجار"


class StubNuqta:
    """Backend stub: returns `text` (or a list of texts, one per call) or raises `error`."""
    name = "openai"

    def __init__(self, text: str | list[str] = NUQTA_SAME, finish: str = "stop", error: Exception | None = None):
        self.texts = text if isinstance(text, list) else [text]
        self.finish, self.error = finish, error
        self.calls = 0
        self.images: list[np.ndarray] = []

    def transcribe(self, img):
        self.images.append(img)
        self.calls += 1
        if self.error:
            raise self.error
        return PrintedOutput(self.texts[min(self.calls - 1, len(self.texts) - 1)], 7, 12, self.finish)

    def info(self):
        return {"backend": self.name, "name": "SalahALHaismawi/Nuqta-Arabic-OCR-4B", "revision": "abc123",
                "servedName": "nuqta-4b", "device": None}

    def status(self):
        return {"backend": self.name, "reachable": True, "modelServed": True}

    def load(self):
        return None


DOWN = PrintedUnavailable("the printed Arabic model server failed (ConnectError)")


def printed_services(settings: Settings, engine: FakeEngine, server: FakeLlmServer | None = None,
                     nuqta: StubNuqta | None = None, enabled: bool = True):
    svc = services(settings, engine, server, hw_enabled=False)
    svc.printed = PrintedService(settings.model_copy(update={"printed_ar_enabled": enabled}),
                                 backend=nuqta or StubNuqta())
    return svc


def page_png(width: int = 1240, height: int = 1754, marks: bool = False) -> bytes:
    """A white A4-shaped page (150 DPI); marks: a few black bars (ink)."""
    img = np.full((height, width, 3), 255, np.uint8)
    if marks:
        for y in range(200, 1400, 120):
            img[y:y + 30, 150:1100] = 0
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()
