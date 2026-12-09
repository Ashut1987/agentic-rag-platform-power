"""Fixed-window rate limiter (in-process, per deployment).

Keyed by tenant/user + route by the caller. This is a single-process
guardrail for POC/accelerator deployments; multi-replica deployments
should enforce limits at the gateway or in Redis/DB. Limit 0 disables.
"""

import threading
import time
from collections import deque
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
