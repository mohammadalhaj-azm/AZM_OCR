"""Per-client rate limits, quotas and synchronous slots, shared by every replica.

From the client registry (`limits:` per client, editable in the dashboard):
- `rate_per_minute`: /v1 requests per minute, any endpoint            -> 429 `rate_limited`
- `quota_per_day` / `quota_per_month`: processing requests (uploads and synchronous calls, not job polling or
  deletion) per UTC day / month                                            -> 429 `quota_exceeded`
- `extract_concurrent`: simultaneous synchronous calls of the client, across all replicas -> 503 `busy`

With the PostgreSQL store the counters live in `ocr_rate_counters` and the slots in `ocr_sync_slots` (migration 008),
so every replica sees the same numbers. With the memory store (one process, development) they are in memory. A client
without limits costs nothing: no query is made. A request refused by a limit doesn't count towards it.
"""

import contextlib
import datetime as dt
import logging
import threading
import uuid

from app.api.clients import Client
from app.api.errors import ApiError
from app.api.permissions import Permission

log = logging.getLogger("app.api")
SLOT_LEASE_S = 600  # a slot whose holder died is free again after this


def _windows(now: dt.datetime) -> dict[str, tuple[dt.datetime, int]]:
    """Window start and seconds until the next window, per bucket."""
    minute = now.replace(second=0, microsecond=0)
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    month = day.replace(day=1)
    next_month = (month + dt.timedelta(days=32)).replace(day=1)
    return {"minute": (minute, 60 - now.second),
            "day": (day, int((day + dt.timedelta(days=1) - now).total_seconds()) + 1),
            "month": (month, int((next_month - now).total_seconds()) + 1)}


def _checks(client: Client, permission: Permission) -> list[tuple[str, int, str]]:
    out = []
    if client.rate_per_minute:
        out.append(("minute", client.rate_per_minute, "rate_limited"))
    if permission.billable:
        if client.quota_per_day is not None:
            out.append(("day", client.quota_per_day, "quota_exceeded"))
        if client.quota_per_month is not None:
            out.append(("month", client.quota_per_month, "quota_exceeded"))
    return out


class Limiter:
    def __init__(self, store=None):
        self.store = store
        self._lock = threading.Lock()
        self._counts: dict[tuple[str, str, dt.datetime], int] = {}
        self._slots: dict[str, int] = {}

    @property
    def pool(self):
        """The PostgreSQL store's pool (shared counters), or None: in-memory counters. Opened with the store."""
        return getattr(self.store, "pool", None) if hasattr(self.store, "reseal_all") else None

    # --- rate limits and quotas ----------------------------------------------------------------------------------
    def check(self, client: Client, permission: Permission) -> None:
        checks = _checks(client, permission)
        if not checks:
            return
        now = dt.datetime.now(dt.timezone.utc)
        windows = _windows(now)
        taken: list[tuple[str, dt.datetime]] = []
        try:
            for bucket, limit, code in checks:
                start, retry = windows[bucket]
                if not self._take(client.id, bucket, start, limit):
                    message = (f"more than {limit} requests per minute" if bucket == "minute"
                               else f"the {'daily' if bucket == 'day' else 'monthly'} quota of {limit} requests is "
                                    "used up")
                    raise ApiError(429, code, message, {"Retry-After": str(retry)})
                taken.append((bucket, start))
        except ApiError:
            for bucket, start in taken:  # a refused request doesn't count
                self._give_back(client.id, bucket, start)
            raise

    def _take(self, owner: str, bucket: str, start: dt.datetime, limit: int) -> bool:
        if self.pool is None:
            with self._lock:
                key = (owner, bucket, start)
                if self._counts.get(key, 0) >= limit:
                    return False
                self._counts[key] = self._counts.get(key, 0) + 1
                if len(self._counts) > 10000:  # forget old windows
                    self._counts = {k: v for k, v in self._counts.items() if k[2] >= start - dt.timedelta(days=62)}
                return True
        with self.pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO ocr_rate_counters AS c (owner, bucket, window_start, count) VALUES (%s, %s, %s, 1) "
                "ON CONFLICT (owner, bucket, window_start) DO UPDATE SET count = c.count + 1 WHERE c.count < %s "
                "RETURNING count", (owner, bucket, start, limit)).fetchone()
        return row is not None

    def _give_back(self, owner: str, bucket: str, start: dt.datetime) -> None:
        if self.pool is None:
            with self._lock:
                key = (owner, bucket, start)
                self._counts[key] = max(0, self._counts.get(key, 0) - 1)
            return
        with self.pool.connection() as conn:
            conn.execute("UPDATE ocr_rate_counters SET count = greatest(count - 1, 0) "
                         "WHERE owner = %s AND bucket = %s AND window_start = %s", (owner, bucket, start))

    def usage(self, owner: str) -> dict[str, int]:
        """The client's current counts (dashboard)."""
        windows = _windows(dt.datetime.now(dt.timezone.utc))
        if self.pool is None:
            with self._lock:
                return {b: self._counts.get((owner, b, w[0]), 0) for b, w in windows.items()}
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT bucket, count FROM ocr_rate_counters WHERE owner = %s AND "
                                "((bucket = 'minute' AND window_start = %s) OR (bucket = 'day' AND window_start = %s) "
                                "OR (bucket = 'month' AND window_start = %s))",
                                (owner, windows["minute"][0], windows["day"][0], windows["month"][0])).fetchall()
        out = {b: 0 for b in windows}
        for r in rows:
            out[r["bucket"]] = r["count"]
        return out

    def purge(self) -> None:
        """Forget windows older than two months (called by the worker's sweep)."""
        if self.pool is None:
            return
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM ocr_rate_counters WHERE window_start < now() - interval '62 days'")
            conn.execute("DELETE FROM ocr_sync_slots WHERE expires_at < now()")

    # --- synchronous slots ---------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def sync_slot(self, client: Client, retry_after: dict[str, str]):
        """One of the client's `extract_concurrent` slots across all replicas, for the duration of the block."""
        limit = client.extract_concurrent
        if not limit or self.pool is None:  # without PostgreSQL the per-process semaphore is the limit
            yield
            return
        holder = uuid.uuid4().hex
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM ocr_sync_slots WHERE owner = %s AND expires_at < now()", (client.id,))
            row = conn.execute(
                "INSERT INTO ocr_sync_slots (owner, slot, holder, expires_at) "
                "SELECT %(o)s, s, %(h)s, now() + make_interval(secs => %(lease)s) FROM generate_series(1, %(n)s) s "
                "WHERE NOT EXISTS (SELECT 1 FROM ocr_sync_slots x WHERE x.owner = %(o)s AND x.slot = s) "
                "ORDER BY s LIMIT 1 ON CONFLICT DO NOTHING RETURNING slot",
                {"o": client.id, "h": holder, "lease": SLOT_LEASE_S, "n": limit}).fetchone()
        if row is None:
            raise ApiError(503, "busy", "too many simultaneous requests for this API key, retry later",
                           retry_after)
        try:
            yield
        finally:
            try:
                with self.pool.connection() as conn:
                    conn.execute("DELETE FROM ocr_sync_slots WHERE holder = %s", (holder,))
            except Exception:  # noqa: BLE001 - the lease expires anyway
                log.warning("could not release a sync slot of %s", client.id)
