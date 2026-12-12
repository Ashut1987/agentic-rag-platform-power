"""Milestone 11 #9 hardening tests.

- Login: per-IP throttle in addition to per-email (credential
  stuffing across many emails from one IP -> 429), socket-peer
  identity by default, X-Forwarded-For only when
  AUTH_TRUST_PROXY_HEADERS is set.
- Logging: request_id filter configured at lifespan startup covers
  loggers created after startup.
- Purge paths parse ISO timestamps (mixed UTC offsets compare by
  instant, not lexicographically).
"""

import logging
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from agentic_rag_platform import api
from agentic_rag_platform.auth.rate_limit import RateLimiter
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.request_metrics import (
    initialize_metrics_store,
    prune_metrics,
    read_dashboard_metrics,
    record_request,
)


class _DenyingAuth:
    def authenticate_password(self, email, password):
        raise ValueError("bad credentials")


def _fake_request(ip="203.0.113.7", headers=None):
    return SimpleNamespace(
        client=SimpleNamespace(host=ip),
        headers=headers or {},
    )


class LoginIpThrottleTests(unittest.TestCase):
    def setUp(self):
        self._env = patch.dict(
            os.environ,
            {"RATE_LIMIT_PER_MINUTE": "20", "RATE_LIMIT_STORE": "memory"},
            clear=False,
        )
        self._env.start()
        self.addCleanup(self._env.stop)
        limiter = RateLimiter()
        patcher = patch.object(api, "_get_limiter", return_value=limiter)
        patcher.start()
        self.addCleanup(patcher.stop)
        auth_patcher = patch.object(api, "_auth_service_or_503", return_value=_DenyingAuth())
        auth_patcher.start()
        self.addCleanup(auth_patcher.stop)

    def _attempt(self, email, ip="203.0.113.7"):
        wrong_password = "wrong-password"  # pragma: allowlist secret
        payload = api.LoginRequest(email=email, password=wrong_password)
        return api.login(payload, _fake_request(ip))

    def test_many_emails_one_ip_throttled(self):
        # Credential stuffing: fresh email each time, same IP. Per-IP
        # cap is min(20, 10) = 10/min, so attempt 11 is 429 even
        # though every email bucket is at 1.
        for i in range(10):
            with self.assertRaises(HTTPException) as caught:
                self._attempt(f"user{i}@x.test")
            self.assertEqual(caught.exception.status_code, 401)
        with self.assertRaises(HTTPException) as caught:
            self._attempt("someone-else@x.test")
        self.assertEqual(caught.exception.status_code, 429)

    def test_same_email_lockout_unchanged(self):
        for _ in range(10):
            with self.assertRaises(HTTPException) as caught:
                self._attempt("victim@x.test")
            self.assertEqual(caught.exception.status_code, 401)
        with self.assertRaises(HTTPException) as caught:
            self._attempt("victim@x.test")
        self.assertEqual(caught.exception.status_code, 429)

    def test_client_ip_forwarded_only_when_trusted(self):
        request = _fake_request(ip="10.0.0.2", headers={"x-forwarded-for": "203.0.113.9, 10.0.0.1"})
        untrusted = SimpleNamespace(auth_trust_proxy_headers=False)
        trusted = SimpleNamespace(auth_trust_proxy_headers=True)
        self.assertEqual(api._client_ip(request, untrusted), "10.0.0.2")
        self.assertEqual(api._client_ip(request, trusted), "203.0.113.9")
        self.assertEqual(api._client_ip(_fake_request(ip="10.0.0.3"), trusted), "10.0.0.3")


class RequestIdLoggingTests(unittest.TestCase):
    def test_logger_created_after_startup_configuration_carries_request_id(self):
        captured = []

        class Capture(logging.Handler):
            def emit(self, record):
                captured.append(record)

        root = logging.getLogger()
        handler = Capture(level=logging.DEBUG)
        root.addHandler(handler)
        token = api.request_id_var.set("req-item9")
        try:
            api._configure_request_id_logging()
            late_logger = logging.getLogger("item9.post.startup")
            late_logger.setLevel(logging.INFO)
            late_logger.info("hello-after-startup")
        finally:
            api.request_id_var.reset(token)
            root.removeHandler(handler)
        ours = [r for r in captured if r.getMessage() == "hello-after-startup"]
        self.assertEqual(len(ours), 1)
        self.assertEqual(ours[0].request_id, "req-item9")


class JobsPurgeMixedOffsetTests(unittest.TestCase):
    def test_mixed_offset_finished_at_compared_by_instant(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "app.sqlite3"
            store = JobStore(db)
            store.init_db()

            def completed(finished_at):
                job, _ = store.enqueue(
                    task_type="retrieve_answer",
                    payload={"task_type": "retrieve_answer", "query": "q?"},
                    tenant_id="t1",
                    scopes=["tasks:create"],
                )
                store.claim_one("w1", lease_seconds=60)
                store.complete(job.id, "w1", {"answer": "secret-ish"})
                with closing(sqlite3.connect(db)) as conn:
                    conn.execute(
                        "UPDATE jobs SET finished_at = ? WHERE id = ?", (finished_at, job.id)
                    )
                    conn.commit()
                return job

            # 2026-12-05T04:00+05:30 == 2026-12-04T22:30Z: OLDER than the
            # 2026-12-05T00:00Z cutoff, though lexicographically later.
            old = completed("2026-12-05T04:00:00+05:30")
            # 2026-12-11T05:00+05:30 == 2026-12-10T23:30Z: newer, keep.
            recent = completed("2026-12-11T05:00:00+05:30")

            scrubbed = store.purge_terminal_payloads(7, now_iso="2026-12-12T00:00:00+00:00")

            self.assertEqual(scrubbed, 1)
            self.assertEqual(store.get(old.id).payload, {})
            self.assertNotEqual(store.get(recent.id).payload, {})


class MetricsPruneMixedOffsetTests(unittest.TestCase):
    def test_mixed_offset_occurred_at_pruned_by_instant(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "metrics.sqlite3"
            initialize_metrics_store(db)
            record_request("mixed-old", "POST", "/api/v1/query", 200, 1.0, path=db)
            record_request("mixed-new", "POST", "/api/v1/query", 200, 1.0, path=db)

            ist = timezone(timedelta(hours=5, minutes=30))
            from datetime import datetime

            now = datetime.now(timezone.utc)
            old_local = (now - timedelta(days=10)).astimezone(ist).isoformat()
            new_local = (now - timedelta(days=1)).astimezone(ist).isoformat()
            with closing(sqlite3.connect(db)) as conn:
                conn.execute(
                    "UPDATE request_metrics SET occurred_at = ? WHERE request_id = 'mixed-old'",
                    (old_local,),
                )
                conn.execute(
                    "UPDATE request_metrics SET occurred_at = ? WHERE request_id = 'mixed-new'",
                    (new_local,),
                )
                conn.commit()

            self.assertEqual(prune_metrics(path=db, retention_days=7), 1)
            self.assertEqual(read_dashboard_metrics(path=db)["summary"]["total_requests"], 1)


if __name__ == "__main__":
    unittest.main()
