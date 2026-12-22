import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agentic_rag_platform.storage.request_metrics import (
    check_tenant_token_budget,
    evaluate_token_budget,
    initialize_metrics_store,
    prune_metrics,
    read_dashboard_metrics,
    record_rating,
    record_request,
    token_usage_today,
)


class RequestMetricsTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "metrics.sqlite3"
        initialize_metrics_store(self.database_path)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_dashboard_aggregates_metadata_without_storing_content(self):
        record_request(
            "request-1",
            "POST",
            "/api/v1/query",
            200,
            125.5,
            retrieved_chunks=5,
            citation_count=3,
            critic_passed=True,
            path=self.database_path,
        )
        record_request(
            "request-2",
            "POST",
            "/api/v1/query",
            200,
            225.5,
            retrieved_chunks=0,
            citation_count=0,
            critic_passed=False,
            path=self.database_path,
        )
        self.assertTrue(record_rating("request-1", "up", self.database_path))

        dashboard = read_dashboard_metrics(path=self.database_path)

        self.assertEqual(dashboard["summary"]["total_requests"], 2)
        self.assertEqual(dashboard["summary"]["critic_rejections"], 1)
        self.assertEqual(dashboard["summary"]["critic_pass_rate_pct"], 50.0)
        self.assertEqual(dashboard["summary"]["positive_feedback"], 1)
        self.assertEqual(len(dashboard["recent_requests"]), 2)
        self.assertNotIn("prompt", dashboard["recent_requests"][0])
        self.assertNotIn("response", dashboard["recent_requests"][0])

        with closing(sqlite3.connect(self.database_path)) as connection:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(request_metrics)")}
        self.assertNotIn("prompt", columns)
        self.assertNotIn("response", columns)

    def test_usage_completeness_mixed_measured_and_unmeasured(self):
        # R5: completeness = calls_with_usage / total_calls per summary
        # and per task type; soft-cap semantics are untouched elsewhere.
        def record(request_id, task_type, tenant="tenant-a", **tokens):
            record_request(
                request_id,
                "POST",
                "/api/v1/tasks",
                200,
                10.0,
                task_type=task_type,
                tenant_id=tenant,
                path=self.database_path,
                **tokens,
            )

        record("m-1", "retrieve_answer", tokens_in=10, tokens_out=5)
        record("m-2", "retrieve_answer", tokens_in=3)  # measured: one side reported
        record("u-1", "retrieve_answer")  # unmeasured: neither side reported
        record("m-3", "extract", tokens_out=7)
        record("u-2", "extract")
        record("other-1", "extract", tenant="tenant-b", tokens_in=99, tokens_out=99)

        dashboard = read_dashboard_metrics(days=7, path=self.database_path, tenant_id="tenant-a")
        summary = dashboard["summary"]
        self.assertEqual(summary["total_calls"], 5)
        self.assertEqual(summary["calls_with_usage"], 3)
        self.assertEqual(summary["completeness_ratio"], 0.6)

        by_task = {row["task_type"]: row for row in dashboard["by_task_type"]}
        self.assertEqual(by_task["retrieve_answer"]["calls_with_usage"], 2)
        self.assertEqual(by_task["retrieve_answer"]["total_calls"], 3)
        self.assertEqual(by_task["retrieve_answer"]["completeness_ratio"], 0.6667)
        self.assertEqual(by_task["retrieve_answer"]["unmeasured_requests"], 1)
        self.assertEqual(by_task["extract"]["completeness_ratio"], 0.5)

        empty = read_dashboard_metrics(days=7, path=self.database_path, tenant_id="tenant-none")
        self.assertEqual(empty["summary"]["total_calls"], 0)
        self.assertEqual(empty["summary"]["calls_with_usage"], 0)
        self.assertIsNone(empty["summary"]["completeness_ratio"])

    def test_recent_requests_limit_applies_in_the_query(self):
        for index in range(8):
            record_request(
                f"request-{index}",
                "POST",
                "/api/v1/query",
                200,
                10.0,
                path=self.database_path,
            )

        dashboard = read_dashboard_metrics(limit=3, path=self.database_path)

        self.assertEqual(dashboard["summary"]["total_requests"], 8)
        self.assertEqual(len(dashboard["recent_requests"]), 3)

    def test_tenant_scoped_dashboard_and_rating(self):
        record_request(
            "tenant-a-1",
            "POST",
            "/api/v1/query",
            200,
            10.0,
            path=self.database_path,
            tenant_id="tenant-a",
        )
        record_request(
            "tenant-b-1",
            "POST",
            "/api/v1/query",
            200,
            20.0,
            path=self.database_path,
            tenant_id="tenant-b",
        )

        dashboard_a = read_dashboard_metrics(path=self.database_path, tenant_id="tenant-a")
        self.assertEqual(dashboard_a["summary"]["total_requests"], 1)
        self.assertEqual(dashboard_a["recent_requests"][0]["tenant_id"], "tenant-a")

        self.assertFalse(
            record_rating("tenant-a-1", "up", self.database_path, tenant_id="tenant-b")
        )
        self.assertTrue(record_rating("tenant-a-1", "up", self.database_path, tenant_id="tenant-a"))

    def test_existing_db_without_tenant_column_migrates(self):
        legacy_path = Path(self.temporary_directory.name) / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy_path)) as connection:
            connection.execute(
                """
                CREATE TABLE request_metrics (
                    request_id TEXT PRIMARY KEY, occurred_at TEXT NOT NULL,
                    method TEXT NOT NULL, route TEXT NOT NULL,
                    status_code INTEGER NOT NULL, latency_ms REAL NOT NULL,
                    retrieved_chunks INTEGER, citation_count INTEGER,
                    critic_passed INTEGER, task_type TEXT,
                    rating TEXT, CHECK (critic_passed IS NULL OR critic_passed IN (0, 1))
                )
                """
            )
            legacy_ts = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
            connection.execute(
                "INSERT INTO request_metrics VALUES ('old-1', ?,"
                " 'POST', '/api/v1/query', 200, 5.0, NULL, NULL, NULL, NULL, NULL)",
                (legacy_ts,),
            )
            connection.commit()

        initialize_metrics_store(legacy_path)
        record_request(
            "new-1",
            "POST",
            "/api/v1/query",
            200,
            5.0,
            path=legacy_path,
            tenant_id="tenant-a",
        )

        dashboard = read_dashboard_metrics(path=legacy_path)
        self.assertEqual(dashboard["summary"]["total_requests"], 2)

    def test_repeat_query_rate_from_query_hashes(self):
        for index, qhash in enumerate(["h1", "h1", "h2"]):
            record_request(
                f"req-{index}",
                "POST",
                "/api/v1/query",
                200,
                10.0,
                path=self.database_path,
                query_hash=qhash,
            )

        dashboard = read_dashboard_metrics(path=self.database_path)

        self.assertEqual(dashboard["summary"]["repeat_query_rate_pct"], 33.3)
        hashes = {row["query_hash"] for row in dashboard["recent_requests"]}
        self.assertEqual(hashes, {"h1", "h2"})

    def test_prune_removes_rows_older_than_retention(self):
        record_request(
            "old-request",
            "POST",
            "/api/v1/query",
            200,
            10.0,
            path=self.database_path,
        )
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute(
                "UPDATE request_metrics SET occurred_at = '2020-01-01T00:00:00+00:00' "
                "WHERE request_id = 'old-request'"
            )
            connection.commit()

        self.assertEqual(prune_metrics(path=self.database_path), 1)
        self.assertEqual(
            read_dashboard_metrics(path=self.database_path)["summary"]["total_requests"], 0
        )

    def test_dashboard_groups_tokens_by_task_type(self):
        record_request(
            "task-a-1",
            "POST",
            "/api/v1/tasks",
            200,
            10.0,
            task_type="retrieve_answer",
            path=self.database_path,
            tenant_id="tenant-a",
            tokens_in=100,
            tokens_out=20,
        )
        record_request(
            "task-a-2",
            "POST",
            "/api/v1/tasks",
            200,
            30.0,
            task_type="retrieve_answer",
            path=self.database_path,
            tenant_id="tenant-a",
            tokens_in=50,
            tokens_out=10,
        )
        record_request(
            "task-a-3",
            "POST",
            "/api/v1/tasks",
            500,
            5.0,
            task_type="extract",
            path=self.database_path,
            tenant_id="tenant-a",
        )
        record_request(
            "task-b-1",
            "POST",
            "/api/v1/tasks",
            200,
            10.0,
            task_type="retrieve_answer",
            path=self.database_path,
            tenant_id="tenant-b",
            tokens_in=999,
            tokens_out=999,
        )

        dashboard = read_dashboard_metrics(path=self.database_path, tenant_id="tenant-a")
        by_task = {row["task_type"]: row for row in dashboard["by_task_type"]}

        self.assertEqual(by_task["retrieve_answer"]["requests"], 2)
        self.assertEqual(by_task["retrieve_answer"]["tokens_in"], 150)
        self.assertEqual(by_task["retrieve_answer"]["tokens_out"], 30)
        self.assertEqual(by_task["retrieve_answer"]["total_tokens"], 180)
        self.assertEqual(by_task["retrieve_answer"]["unmeasured_requests"], 0)
        self.assertEqual(by_task["extract"]["requests"], 1)
        self.assertEqual(by_task["extract"]["errors"], 1)
        self.assertEqual(by_task["extract"]["unmeasured_requests"], 1)

    def test_token_usage_today_distinguishes_known_unmeasured_and_other_days(self):
        record_request(
            "known-1",
            "POST",
            "/api/v1/tasks",
            200,
            1.0,
            path=self.database_path,
            tenant_id="t1",
            tokens_in=70,
            tokens_out=30,
        )
        record_request(
            "unmeasured-1",
            "POST",
            "/api/v1/tasks",
            200,
            1.0,
            path=self.database_path,
            tenant_id="t1",
        )
        record_request(
            "other-tenant",
            "POST",
            "/api/v1/tasks",
            200,
            1.0,
            path=self.database_path,
            tenant_id="t2",
            tokens_in=999,
            tokens_out=999,
        )
        record_request(
            "yesterday",
            "POST",
            "/api/v1/tasks",
            200,
            1.0,
            path=self.database_path,
            tenant_id="t1",
            tokens_in=500,
            tokens_out=500,
        )
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute(
                "UPDATE request_metrics SET occurred_at = '2020-01-01T00:00:00+00:00' "
                "WHERE request_id = 'yesterday'"
            )
            connection.commit()

        usage = token_usage_today("t1", self.database_path)
        self.assertEqual(usage["known_tokens"], 100)
        self.assertEqual(usage["unmeasured_requests"], 1)
        self.assertEqual(usage["requests"], 2)

        self.assertEqual(evaluate_token_budget(100, 0, 0), (True, "disabled"))
        self.assertEqual(evaluate_token_budget(100, 0, 100), (False, "exceeded"))
        self.assertEqual(evaluate_token_budget(50, 3, 100), (True, "unmeasured_present"))
        self.assertEqual(evaluate_token_budget(50, 0, 100), (True, "within_cap"))

        budget = check_tenant_token_budget("t1", 100, self.database_path)
        self.assertFalse(budget["allowed"])
        self.assertEqual(budget["cap"], 100)

    def test_rating_only_applies_to_a_recorded_chat_query(self):
        record_request(
            "task-1",
            "POST",
            "/api/v1/tasks",
            200,
            20,
            task_type="extract",
            path=self.database_path,
        )

        self.assertFalse(record_rating("missing", "up", self.database_path))
        self.assertFalse(record_rating("task-1", "up", self.database_path))


if __name__ == "__main__":
    unittest.main()
