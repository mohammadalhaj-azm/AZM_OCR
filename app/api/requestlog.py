"""The request log: one row per /v1 request, successful or not, for the dashboard's API requests view.

The middleware hands each finished request to `RequestLog.add` (a bounded in-process queue, no I/O on the request
path); a background thread inserts them in batches every second. When the queue is full, rows are dropped and
counted (`dropped`), never the request. With the memory store the latest rows stay in RAM only.

Privacy: route templates (`/v1/jobs/{job_id}`), never raw paths, query strings, file names or content. Rows older
than REQUEST_LOG_RETENTION_DAYS are deleted hourly.
"""

import datetime as dt
import logging
import queue
import threading
import time
from collections import deque

from app.admin.store import percentiles

log = logging.getLogger("app.api")
WRITER_THREAD = "request-log-writer"
COLUMNS = ("at", "request_id", "client_id", "method", "route", "permission", "kind", "status", "error_code",
           "duration_ms", "bytes_in", "bytes_out", "job_id", "tokens_in", "tokens_out", "llm_calls", "instance")
FILTERS = ("client_id", "route", "status", "request_id", "kind", "job_id")


class RequestLog:
    def __init__(self, store, settings, instance: str = ""):
        self.store, self.s, self.instance = store, settings, instance
        self.recent: deque[dict] = deque(maxlen=5000)
        self._queue: queue.Queue[dict] = queue.Queue(maxsize=20000)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_purge = 0.0
        self.dropped = 0

    @property
    def pool(self):
        return getattr(self.store, "pool", None) if hasattr(self.store, "reseal_all") else None

    # --- writing ------------------------------------------------------------------------------------------------
    def add(self, row: dict) -> None:
        if not self.s.request_log_enabled:
            return
        row = {k: row.get(k) for k in COLUMNS} | {"at": row.get("at") or time.time(), "instance": self.instance}
        with self._lock:
            self.recent.append(row)
        if self.pool is not None:
            try:
                self._queue.put_nowait(row)
            except queue.Full:
                self.dropped += 1

    def start(self) -> None:
        if self.pool is None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name=WRITER_THREAD, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self.flush()

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            try:
                self.flush()
                if time.monotonic() - self._last_purge > 3600:
                    self._last_purge = time.monotonic()
                    self.purge()
            except Exception as e:  # noqa: BLE001 - the database may be away; rows wait in the queue
                log.warning("request log write failed error=%s", type(e).__name__)

    def flush(self) -> int:
        if self.pool is None:
            return 0
        rows = []
        while len(rows) < 1000:
            try:
                rows.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if not rows:
            return 0
        values = [tuple(dt.datetime.fromtimestamp(r["at"], dt.timezone.utc) if k == "at" else r[k] for k in COLUMNS)
                  for r in rows]
        with self.pool.connection() as conn, conn.cursor() as cur:
            cur.executemany(f"INSERT INTO ocr_request_log ({', '.join(COLUMNS)}) "
                            f"VALUES ({', '.join(['%s'] * len(COLUMNS))})", values)
        return len(rows)

    def purge(self) -> int:
        days = self.s.request_log_retention_days
        if days <= 0:
            return 0
        if self.pool is None:
            cutoff = time.time() - days * 86400
            with self._lock:
                keep = [r for r in self.recent if r["at"] >= cutoff]
                self.recent.clear()
                self.recent.extend(keep)
            return 0
        with self.pool.connection() as conn:
            return conn.execute("DELETE FROM ocr_request_log WHERE at < now() - make_interval(days => %s)",
                                (days,)).rowcount

    # --- reading (dashboard) ------------------------------------------------------------------------------------
    def query(self, since: float, until: float | None = None, limit: int = 200, **filters) -> list[dict]:
        filters = {k: v for k, v in filters.items() if k in FILTERS and v not in (None, "")}
        until = until or time.time() + 1
        if self.pool is None:
            with self._lock:
                rows = [r for r in self.recent if since <= r["at"] < until
                        and all(str(r.get(k)) == str(v) for k, v in filters.items())]
            return sorted(rows, key=lambda r: r["at"], reverse=True)[:limit]
        where = ["at >= to_timestamp(%s)", "at < to_timestamp(%s)"] + [f"{k} = %s" for k in filters]
        params = [since, until, *filters.values(), limit]
        with self.pool.connection() as conn:
            rows = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM ocr_request_log WHERE {' AND '.join(where)} "
                                "ORDER BY at DESC LIMIT %s", params).fetchall()
        return [{**r, "at": r["at"].timestamp()} for r in rows]

    def stats(self, since: float, client_id: str | None = None) -> list[dict]:
        """Per route (and client when not filtered): count, errors, p50/p95/p99 duration, tokens."""
        if self.pool is None:
            groups: dict[tuple, list[dict]] = {}
            with self._lock:
                for r in self.recent:
                    if r["at"] >= since and (not client_id or r["client_id"] == client_id):
                        groups.setdefault((r["method"], r["route"]), []).append(r)
            out = []
            for (method, route), rows in groups.items():
                ms = sorted(r["duration_ms"] for r in rows)
                p = percentiles(ms)
                out.append({"method": method, "route": route, "count": len(rows),
                            "errors": sum(r["status"] >= 400 for r in rows), "p50": p["p50"], "p95": p["p95"],
                            "p99": ms[min(len(ms) - 1, int(len(ms) * 0.99))] if ms else None,
                            "tokensIn": sum(r["tokens_in"] or 0 for r in rows),
                            "tokensOut": sum(r["tokens_out"] or 0 for r in rows)})
            return sorted(out, key=lambda r: -r["count"])
        params: list = [since]
        extra = ""
        if client_id:
            extra, params = " AND client_id = %s", [since, client_id]
        with self.pool.connection() as conn:
            rows = conn.execute(
                "SELECT method, route, count(*) AS count, count(*) FILTER (WHERE status >= 400) AS errors, "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY duration_ms) AS p50, "
                "percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms) AS p95, "
                "percentile_cont(0.99) WITHIN GROUP (ORDER BY duration_ms) AS p99, "
                "coalesce(sum(tokens_in), 0) AS tokens_in, coalesce(sum(tokens_out), 0) AS tokens_out "
                f"FROM ocr_request_log WHERE at >= to_timestamp(%s){extra} GROUP BY method, route ORDER BY count DESC",
                params).fetchall()
        return [{"method": r["method"], "route": r["route"], "count": r["count"], "errors": r["errors"],
                 "p50": _round(r["p50"]), "p95": _round(r["p95"]), "p99": _round(r["p99"]),
                 "tokensIn": int(r["tokens_in"]), "tokensOut": int(r["tokens_out"])} for r in rows]


def _round(v):
    return None if v is None else round(float(v))
