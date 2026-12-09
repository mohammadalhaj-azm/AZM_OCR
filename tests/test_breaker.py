"""Circuit breaker (app/breaker.py) and its use in the LLM client."""

import time

import httpx
import pytest

from app.breaker import Breaker, CircuitOpen
from app.config import Settings
from app.detection.llm import LlmClient, LlmError


def test_breaker_opens_after_failures_and_probes_once():
    b = Breaker("x", failures=2, open_s=0.2)
    b.before(); b.failure()  # noqa: E702
    b.before(); b.failure()  # noqa: E702
    assert b.state == "open"
    with pytest.raises(CircuitOpen):
        b.before()
    time.sleep(0.25)
    b.before()  # the probe
    with pytest.raises(CircuitOpen):
        b.before()  # only one probe at a time
    b.success()
    assert b.state == "closed"
    b.before()


def test_breaker_off():
    b = Breaker("x", failures=0)
    for _ in range(10):
        b.failure()
        b.before()


def test_llm_fails_fast_while_the_server_is_down():
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectError("down")

    s = Settings(_env_file=None, llm_breaker_failures=2, llm_breaker_open_s=60)
    llm = LlmClient(s, transport=httpx.MockTransport(handler))
    for _ in range(2):
        with pytest.raises(LlmError):
            llm._post(s.llm_text_model, [], 5, {}, "x", 10)
    with pytest.raises(LlmError, match="circuit open"):
        llm._post(s.llm_text_model, [], 5, {}, "x", 10)
    assert len(calls) == 2  # the third call never reached the server
