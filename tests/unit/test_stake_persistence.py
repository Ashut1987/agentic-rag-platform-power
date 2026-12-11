"""StakeProfile Phase 1.1 persistence tests (Milestone 8 #1):
tenant stake columns, CLI flags, migration, and per-tenant purge.
"""

import io
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_rag_platform.auth.cli import main as auth_main
from agentic_rag_platform.auth.store import AppDbStore
from agentic_rag_platform.storage.jobs import JobStore


class TenantStakeStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = AppDbStore(Path(self._tmp.name) / "app.sqlite3")
        self.store.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def test_stake_round_trips_and_defaults_to_none(self):
        tenant = self.store.create_tenant(
            "acme",
            "Acme",
            stake_profile="regulated-enterprise",
            data_classification="confidential",
            retention_days=30,
        )
        fetched = self.store.get_tenant_by_slug("acme")
        self.assertEqual(fetched, tenant)
        self.assertEqual(fetched.stake_profile, "regulated-enterprise")
        self.assertEqual(fetched.data_classification, "confidential")
        self.assertEqual(fetched.retention_days, 30)

        self.store.create_tenant("globex", "Globex")
        fetched_plain = self.store.get_tenant_by_slug("globex")
        self.assertIsNone(fetched_plain.stake_profile)
        self.assertIsNone(fetched_plain.data_classification)
        self.assertIsNone(fetched_plain.retention_days)

    def test_invalid_stake_values_rejected(self):
        with self.assertRaises(ValueError):
            self.store.create_tenant("acme", "Acme", data_classification="top-secret")
        with self.assertRaises(ValueError):
            self.store.create_tenant("acme", "Acme", retention_days=0)
        with self.assertRaises(ValueError):
            self.store.create_tenant("acme", "Acme", stake_profile="")

    def test_legacy_tenants_table_migrates_with_null_stake(self):
        legacy = Path(self._tmp.name) / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy)) as conn:
            conn.execute(
                "CREATE TABLE tenants (id TEXT PRIMARY KEY, slug TEXT UNIQUE NOT NULL,"
                " name TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO tenants VALUES ('t1', 'acme', 'Acme', '2026-01-01T00:00:00+00:00')"
            )
            conn.commit()
        store = AppDbStore(legacy)
        store.init_db()
        tenant = store.get_tenant_by_slug("acme")
        self.assertIsNotNone(tenant)
        self.assertIsNone(tenant.stake_profile)
        self.assertIsNone(tenant.retention_days)

    def test_cli_create_tenant_persists_stake_flags(self):
        db = Path(self._tmp.name) / "cli.sqlite3"
        argv = [
            "agentic-rag-auth",
            "create-tenant",
            "--slug",
            "acme",
            "--name",
            "Acme",
            "--stake-preset",
            "regulated-enterprise",
            "--classification",
            "confidential",
            "--retention-days",
            "30",
        ]
        out = io.StringIO()
        with patch.dict("os.environ", {"APP_DB_FILE": str(db)}, clear=False):
            with patch.object(sys, "argv", argv):
                with redirect_stdout(out):
                    auth_main()
        self.assertIn("stake=regulated-enterprise", out.getvalue())
        tenant = AppDbStore(db).get_tenant_by_slug("acme")
        self.assertEqual(tenant.stake_profile, "regulated-enterprise")
        self.assertEqual(tenant.data_classification, "confidential")
        self.assertEqual(tenant.retention_days, 30)


def _finished_days_ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


class PerTenantPurgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "app.sqlite3"
        self.store = JobStore(self.db)
        self.store.init_db()
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute("CREATE TABLE tenants (id TEXT PRIMARY KEY, retention_days INTEGER)")
            conn.executemany(
                "INSERT INTO tenants (id, retention_days) VALUES (?, ?)",
                [("tenant-short", 1), ("tenant-long", 90), ("tenant-default", None)],
            )
            conn.commit()

    def tearDown(self):
        self._tmp.cleanup()

    def _completed_job(self, tenant_id, finished_days_ago):
        job, _ = self.store.enqueue(
            task_type="retrieve_answer",
            payload={"task_type": "retrieve_answer", "query": "q"},
            tenant_id=tenant_id,
        )
        claimed = self.store.claim_one("w1", lease_seconds=60)
        self.assertEqual(claimed.id, job.id)
        self.store.complete(job.id, "w1", {"answer": "secret answer text"})
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute(
                "UPDATE jobs SET finished_at = ? WHERE id = ?",
                (_finished_days_ago(finished_days_ago), job.id),
            )
            conn.commit()
        return job

    def test_purge_honours_per_tenant_retention(self):
        short = self._completed_job("tenant-short", 2)  # retention 1d -> scrub
        long = self._completed_job("tenant-long", 2)  # retention 90d -> keep
        default_old = self._completed_job("tenant-default", 10)  # global 7d -> scrub
        default_recent = self._completed_job("tenant-default", 2)  # global 7d -> keep
        orphan = self._completed_job(None, 10)  # no tenant -> global -> scrub

        scrubbed = self.store.purge_terminal_payloads(7)

        self.assertEqual(scrubbed, 3)
        self.assertEqual(self.store.get(short.id).payload, {})
        self.assertIsNone(self.store.get(short.id).result)
        self.assertNotEqual(self.store.get(long.id).payload, {})
        self.assertEqual(self.store.get(default_old.id).payload, {})
        self.assertNotEqual(self.store.get(default_recent.id).payload, {})
        self.assertEqual(self.store.get(orphan.id).payload, {})


class SeedTenantFlagTests(unittest.TestCase):
    def test_stake_flags_forwarded_only_when_set(self):
        from agentic_rag_platform import deployment, deployment_compose

        calls = []

        def fake_run_compose(args, **kwargs):
            calls.append(list(args))
            if "list-tenants" in args:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch.object(deployment_compose, "run_compose", fake_run_compose):
            deployment.seed_tenant(
                Path(".env"),
                Path("compose.yaml"),
                {},
                "acme",
                stake_preset="private-pilot",
                data_classification="internal",
                retention_days=14,
            )
        create_call = [c for c in calls if "create-tenant" in c][0]
        self.assertIn("--stake-preset", create_call)
        self.assertIn("private-pilot", create_call)
        self.assertIn("--classification", create_call)
        self.assertIn("--retention-days", create_call)

        calls.clear()
        with patch.object(deployment_compose, "run_compose", fake_run_compose):
            deployment.seed_tenant(Path(".env"), Path("compose.yaml"), {}, "globex")
        create_call = [c for c in calls if "create-tenant" in c][0]
        self.assertNotIn("--stake-preset", create_call)


if __name__ == "__main__":
    unittest.main()
