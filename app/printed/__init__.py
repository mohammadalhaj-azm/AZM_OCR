"""Printed Arabic/English documents: Arabic pages read by a document VLM (Nuqta), cross-checked with PaddleOCR.

Experimental: POST /v1/printed/extract-and-answer (app/api/routes/printed.py). See app/printed/service.py.
"""

from app.printed.backends import PrintedUnavailable
from app.printed.service import LANGS, PRINTED_TASK, PrintedOptions, PrintedService, extract_printed

__all__ = ["LANGS", "PRINTED_TASK", "PrintedOptions", "PrintedService", "PrintedUnavailable", "extract_printed"]
