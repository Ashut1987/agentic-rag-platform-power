"""Fixed-window rate limiters.

``RateLimiter`` is in-process (single replica). ``SqliteRateLimiter``
persists counters in the app DB so multiple API processes on one host
share limits (``RATE_LIMIT_STORE=sqlite``); true multi-host deployments
should enforce limits at the gateway or in Redis/Postgres. Limit 0
disables. Keys are hashed before storage (they may contain emails).
"""

import hashlib
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing
from pathlib import Path
from typing import Deque, Dict, Optional


class RateLimiter:
    def __init__(self) -> None:
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, limit_per_minute: int, *, now: Optional[float] = None) -> bool:
        if limit_per_minute <= 0:
            return True
        current = time.monotonic() if now is None else now
        cutoff = current - 60.0
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= limit_per_minute:
                return False
            hits.append(current)
            return True


class SqliteRateLimiter:
    """DB-backed fixed-window limiter shared across processes on one host."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS rate_hits ("
                " key_hash TEXT NOT NULL, window_start INTEGER NOT NULL,"
                " count INTEGER NOT NULL, PRIMARY KEY (key_hash, window_start))"
            )
            conn.commit()

    def allow(self, key: str, limit_per_minute: int, *, now: Optional[float] = None) -> bool:
        if limit_per_minute <= 0:
            return True
        current = time.time() if now is None else now
        bucket = int(current // 60)
        key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
        with closing(sqlite3.connect(self.path, timeout=10, isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT count FROM rate_hits WHERE key_hash = ? AND window_start = ?",
                    (key_hash, bucket),
                ).fetchone()
                count = int(row[0]) if row else 0
                if count >= limit_per_minute:
                    conn.execute("COMMIT")
                    return False
                conn.execute(
                    "INSERT INTO rate_hits (key_hash, window_start, count) VALUES (?, ?, 1)"
                    " ON CONFLICT(key_hash, window_start) DO UPDATE SET count = count + 1",
                    (key_hash, bucket),
                )
                conn.execute("DELETE FROM rate_hits WHERE window_start < ?", (bucket - 1,))
                conn.execute("COMMIT")
                return True
            except Exception:
                conn.execute("ROLLBACK")
                raise
