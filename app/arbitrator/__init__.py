"""Arbitrator eligibility (experimental, POST /v1/arbitrator/eligibility): Nuqta extraction + the text LLM."""

from app.arbitrator.service import LlmError, assess

__all__ = ["LlmError", "assess"]
