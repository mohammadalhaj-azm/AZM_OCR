"""OCR backends: PaddleOCR in this process (app/ocr/engine.py) or a hosted layout service (app/ocr/remote.py)."""

from app.config import Settings


def make_ocr(settings: Settings):
    """The OCR engine for OCR_BACKEND: an OcrPool (local) or a RemoteOcrEngine (remote); same interface."""
    if settings.ocr_backend == "remote":
        from app.ocr.remote import RemoteOcrEngine

        return RemoteOcrEngine(settings)
    from app.ocr.engine import OcrPool

    return OcrPool(settings)


def ocr_ready(settings: Settings) -> bool:
    """Local: the model files are on disk. Remote: the service answers GET /health (cached a few seconds)."""
    if settings.ocr_backend == "remote":
        from app.ocr.remote import remote_healthy

        return remote_healthy(settings)
    from app.ocr.engine import OcrEngine

    return OcrEngine(settings).models_present()
