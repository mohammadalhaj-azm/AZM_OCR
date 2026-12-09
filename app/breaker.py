"""A small circuit breaker for calls to a model server.

After `failures` consecutive failures the breaker opens: calls fail at once (no waiting for a timeout) for
`open_s` seconds. Then one call is let through (half-open): success closes the breaker, failure opens it again.
Thread-safe; one breaker per server. `failures` = 0 turns it off.
"""

import threading
import time


class CircuitOpen(RuntimeError):
    pass


class Breaker:
    def __init__(self, name: str, failures: int = 5, open_s: float = 30.0):
        self.name, self.failures, self.open_s = name, failures, open_s
        self._lock = threading.Lock()
        self._count = 0
        self._opened_at: float | None = None
        self._probing = False

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            return "half-open" if time.monotonic() - self._opened_at >= self.open_s else "open"

    def before(self) -> None:
        """Raise CircuitOpen when calls must not be made now."""
        if self.failures <= 0:
            return
        with self._lock:
            if self._opened_at is None:
                return
            if time.monotonic() - self._opened_at < self.open_s or self._probing:
                raise CircuitOpen(f"{self.name} is failing: calls are paused (circuit open)")
            self._probing = True  # this call is the probe

    def success(self) -> None:
        with self._lock:
            self._count, self._opened_at, self._probing = 0, None, False

    def failure(self) -> None:
        if self.failures <= 0:
            return
        with self._lock:
            self._count += 1
            if self._probing or self._count >= self.failures:
                self._opened_at, self._probing = time.monotonic(), False
