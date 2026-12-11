"""Source registry contract tests (Milestone 10 #2)."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import ValidationError

from agentic_rag_platform.ingestion.sources import (
    SourceSpec,
    load_sources,
    register_source_schedules,
    schedule_name_for,
)
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.schedules import ScheduleStore

NOW = datetime(2026, 12, 11, 10, 7, tzinfo=timezone.utc)

VALID_YAML = """
sources:
  - name: nightly-handbook
    listing_urls: ["https://example.invalid/handbook/index"]
    parser: handbook_listing
    schedule: "0 2 * * *"
    doc_types: ["txt", "pdf"]
  - name: dormant-feed
    listing_urls: ["https://example.invalid/feed.xml"]
    parser: feed_listing
    schedule: "*/30 * * * *"
    enabled: false
"""


class SourceSpecValidationTests(unittest.TestCase):
    def _spec(self, **overrides):
        values = {
            "name": "nightly-handbook",
            "listing_urls": ["https://example.invalid/handbook/index"],
            "parser": "handbook_listing",
            "schedule": "0 2 * * *",
        }
        values.update(overrides)
        return SourceSpec.model_validate(values)

    def test_valid_spec_defaults(self):
        spec = self._spec()
        self.assertTrue(spec.enabled)
        self.assertEqual(spec.doc_types, [])

    def test_url_must_be_http_without_credentials_or_query(self):
        for bad in (
            "ftp://example.invalid/x",
            "https://user:pass@example.invalid/x",  # pragma: allowlist secret
            "https://example.invalid/x?token=abc",
            "https://example.invalid/x#frag",
            "example.invalid/no-scheme",
        ):
            with self.assertRaises(ValidationError, msg=bad):
                self._spec(listing_urls=[bad])

    def test_duplicate_urls_within_source_rejected(self):
        with self.assertRaises(ValidationError):
            self._spec(
                listing_urls=[
                    "https://example.invalid/a",
                    "https://example.invalid/a",
                ]
            )

    def test_invalid_cron_and_parser_and_name_rejected(self):
        with self.assertRaises(ValidationError):
            self._spec(schedule="not-a-cron-expression")
        with self.assertRaises(ValidationError):
            self._spec(parser="Handbook Listing")
        with self.assertRaises(ValidationError):
            self._spec(name="Bad Name")

    def test_unknown_fields_forbidden(self):
        with self.assertRaises(ValidationError):
            self._spec(api_key="should-not-be-here")  # pragma: allowlist secret


class LoadSourcesTests(unittest.TestCase):
    def _write(self, directory, content):
        path = Path(directory) / "sources.yaml"
        path.write_text(content, encoding="utf-8")
        return path

    def test_loads_valid_and_disabled_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            sources = load_sources(self._write(directory, VALID_YAML))
        self.assertEqual([s.name for s in sources], ["nightly-handbook", "dormant-feed"])
        self.assertTrue(sources[0].enabled)
        self.assertFalse(sources[1].enabled)
        self.assertEqual(sources[0].doc_types, ["txt", "pdf"])

    def test_duplicate_names_and_urls_rejected(self):
        duplicate_name = VALID_YAML.replace("dormant-feed", "nightly-handbook")
        duplicate_url = VALID_YAML.replace(
            "https://example.invalid/feed.xml",
            "https://example.invalid/handbook/index",
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValidationError):
                load_sources(self._write(directory, duplicate_name))
            with self.assertRaises(ValidationError):
                load_sources(self._write(directory, duplicate_url))

    def test_unknown_top_level_key_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, VALID_YAML + "surprise: true\n")
            with self.assertRaises(ValidationError):
                load_sources(path)


class RegisterSourceSchedulesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "app.sqlite3"
        self.schedules = ScheduleStore(self.db)
        self.schedules.init_db()
        self.jobs = JobStore(self.db)
        self.jobs.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _specs(self):
        return [
            SourceSpec.model_validate(
                {
                    "name": "nightly-handbook",
                    "listing_urls": ["https://example.invalid/handbook/index"],
                    "parser": "handbook_listing",
                    "schedule": "0 2 * * *",
                    "doc_types": ["txt"],
                }
            ),
            SourceSpec.model_validate(
                {
                    "name": "dormant-feed",
                    "listing_urls": ["https://example.invalid/feed.xml"],
                    "parser": "feed_listing",
                    "schedule": "*/30 * * * *",
                    "enabled": False,
                }
            ),
        ]

    def test_registers_enabled_only_and_idempotent(self):
        records = register_source_schedules(
            self.schedules, self._specs(), tenant_id="t1", tenant_slug="acme"
        )
        self.assertEqual([r.name for r in records], [schedule_name_for("nightly-handbook")])
        record = records[0]
        self.assertEqual(record.task_type, "ingest_source")
        self.assertEqual(record.cron_expr, "0 2 * * *")
        self.assertEqual(record.payload["source_name"], "nightly-handbook")
        self.assertEqual(record.payload["parser"], "handbook_listing")
        self.assertEqual(record.tenant_slug, "acme")

        again = register_source_schedules(
            self.schedules, self._specs(), tenant_id="t1", tenant_slug="acme"
        )
        self.assertEqual(again[0].id, record.id)
        self.assertEqual(len(self.schedules.list_schedules("t1")), 1)

    def test_scheduler_materialises_fixture_source_job(self):
        (record,) = register_source_schedules(
            self.schedules, self._specs()[:1], tenant_id="t1", tenant_slug="acme"
        )
        past = (NOW - timedelta(minutes=5)).isoformat()
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute(
                "UPDATE scheduled_jobs SET next_run_at = ? WHERE id = ?", (past, record.id)
            )
            conn.commit()

        created = self.schedules.materialise_due(NOW, self.jobs)
        self.assertEqual(len(created), 1)
        job = created[0]
        self.assertEqual(job.task_type, "ingest_source")
        self.assertEqual(job.tenant_id, "t1")
        self.assertEqual(job.tenant_slug, "acme")
        self.assertEqual(job.idempotency_key, f"source-nightly-handbook:{past}")
        self.assertEqual(job.payload["source_name"], "nightly-handbook")
        self.assertIn("https://example.invalid/handbook/index", job.payload["listing_urls"])


if __name__ == "__main__":
    unittest.main()
