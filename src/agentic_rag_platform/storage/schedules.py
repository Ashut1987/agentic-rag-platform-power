"""Scheduled jobs store (Milestone 8 #5).

`scheduled_jobs` rows are materialised into durable jobs by the
worker poller. Firing is idempotent: each fire enqueues with the
idempotency key `<name>:<scheduled_for>` (reusing the jobs unique
index), and the schedule advances via compare-and-swap on
`next_run_at`, so concurrent pollers cannot double-fire. Missed
slots are skipped, not backfilled: after a late materialisation the
next run is computed from *now*, producing at most one catch-up job.
Payload templates are operator-supplied via CLI (admin surface, no
HTTP in M8) and must be secret-free by construction.
"""

import json
import re
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import croniter as croniter_module

from .jobs import JobRecord, JobStore

_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,79}$")
DEFAULT_SCOPES = ["tasks:create", "tasks:read"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scheduled_jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    cron_expr TEXT NOT NULL,
    task_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    tenant_id TEXT,
    tenant_slug TEXT,
    scopes_json TEXT NOT NULL DEFAULT '[]',
    enabled INTEGER NOT NULL DEFAULT 1,
    expect_output INTEGER NOT NULL DEFAULT 0,
    last_run_at TEXT,
    next_run_at TEXT NOT NULL,
    last_job_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS scheduled_jobs_due_idx
    ON scheduled_jobs(enabled, next_run_at);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _next_after(cron_expr: str, base: datetime) -> datetime:
    try:
        return croniter_module.croniter(cron_expr, base).get_next(datetime)
    except Exception as error:  # noqa: BLE001 - re-raised as a clear ValueError
        raise ValueError(f"Invalid cron expression {cron_expr!r}: {error}") from error


@dataclass(frozen=True)
class ScheduledJobRecord:
    id: str
    name: str
    cron_expr: str
    task_type: str
    payload: Dict[str, Any]
    tenant_id: Optional[str]
    tenant_slug: Optional[str]
    scopes: List[str]
    enabled: bool
    last_run_at: Optional[str]
    next_run_at: str
    last_job_id: Optional[str]
    created_at: str
    updated_at: str
    expect_output: bool = False


class ScheduleStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def init_db(self) -> None:
        with closing(sqlite3.connect(self.path, timeout=10)) as connection:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(_SCHEMA)
            columns = {row[1] for row in connection.execute("PRAGMA table_info(scheduled_jobs)")}
            if columns and "expect_output" not in columns:
                connection.execute(
                    "ALTER TABLE scheduled_jobs ADD COLUMN expect_output INTEGER NOT NULL DEFAULT 0"
                )
            connection.commit()

    @staticmethod
    def _from_row(row: sqlite3.Row) -> ScheduledJobRecord:
        data = dict(row)
        payload = json.loads(data.pop("payload_json"))
        scopes = json.loads(data.pop("scopes_json") or "[]")
        data["enabled"] = bool(data["enabled"])
        data["expect_output"] = bool(data.get("expect_output") or 0)
        return ScheduledJobRecord(payload=payload, scopes=scopes, **data)

    def create_schedule(
        self,
        *,
        name: str,
        cron_expr: str,
        task_type: str,
        payload: Dict[str, Any],
        tenant_id: Optional[str] = None,
        tenant_slug: Optional[str] = None,
        scopes: Optional[List[str]] = None,
        enabled: bool = True,
        expect_output: bool = False,
        now: Optional[datetime] = None,
    ) -> ScheduledJobRecord:
        if not _NAME_PATTERN.match(name or ""):
            raise ValueError("schedule name must be lowercase slug form ([a-z0-9_-], max 80).")
        if not task_type or not task_type.strip():
            raise ValueError("task_type must not be blank.")
        current = now or datetime.now(timezone.utc)
        next_run = _next_after(cron_expr, current)
        record = ScheduledJobRecord(
            id=uuid.uuid4().hex,
            name=name,
            cron_expr=cron_expr,
            task_type=task_type,
            payload=dict(payload),
            tenant_id=tenant_id,
            tenant_slug=tenant_slug,
            scopes=list(scopes) if scopes else list(DEFAULT_SCOPES),
            enabled=enabled,
            expect_output=expect_output,
            last_run_at=None,
            next_run_at=next_run.isoformat(),
            last_job_id=None,
            created_at=current.isoformat(),
            updated_at=current.isoformat(),
        )
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM scheduled_jobs WHERE name = ? AND tenant_id IS ?",
                (name, tenant_id),
            ).fetchone()
            if existing is not None:
                raise ValueError(f"Schedule {name!r} already exists for this tenant.")
            conn.execute(
                "INSERT INTO scheduled_jobs (id, name, cron_expr, task_type, payload_json,"
                " tenant_id, tenant_slug, scopes_json, enabled, expect_output, last_run_at,"
                " next_run_at, last_job_id, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.name,
                    record.cron_expr,
                    record.task_type,
                    json.dumps(record.payload),
                    record.tenant_id,
                    record.tenant_slug,
                    json.dumps(record.scopes),
                    int(record.enabled),
                    int(record.expect_output),
                    record.last_run_at,
                    record.next_run_at,
                    record.last_job_id,
                    record.created_at,
                    record.updated_at,
                ),
            )
        return record

    def get_schedule(
        self, name: str, tenant_id: Optional[str] = None
    ) -> Optional[ScheduledJobRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM scheduled_jobs WHERE name = ? AND (? IS NULL OR tenant_id IS ?)"
                " ORDER BY created_at LIMIT 1",
                (name, tenant_id, tenant_id),
            ).fetchone()
        return self._from_row(row) if row else None

    def get_schedule_by_last_job_id(self, job_id: str) -> Optional[ScheduledJobRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM scheduled_jobs WHERE last_job_id = ? ORDER BY updated_at DESC LIMIT 1",
                (job_id,),
            ).fetchone()
        return self._from_row(row) if row else None

    def list_schedules(
        self, tenant_id: Optional[str] = None, *, enabled_only: bool = False
    ) -> List[ScheduledJobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scheduled_jobs"
                " WHERE (? IS NULL OR tenant_id IS ?) AND (? = 0 OR enabled = 1)"
                " ORDER BY name",
                (tenant_id, tenant_id, int(enabled_only)),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def remove_schedule(self, schedule_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM scheduled_jobs WHERE id = ?", (schedule_id,))
            return cursor.rowcount == 1

    def due_schedules(self, now: datetime) -> List[ScheduledJobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scheduled_jobs WHERE enabled = 1 AND next_run_at <= ?"
                " ORDER BY next_run_at",
                (now.isoformat(),),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def mark_run(self, schedule_id: str, job_id: str, scheduled_for: str, now: datetime) -> bool:
        """Advance a schedule after materialising its fire (CAS on next_run_at).

        Returns False when another poller already advanced this fire.
        The next run is computed from `now` — missed slots are skipped,
        never backfilled beyond the one job just materialised.
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT cron_expr FROM scheduled_jobs WHERE id = ? AND next_run_at = ?",
                    (schedule_id, scheduled_for),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return False
                next_run = _next_after(row["cron_expr"], now)
                cursor = conn.execute(
                    "UPDATE scheduled_jobs SET last_run_at = ?, last_job_id = ?,"
                    " next_run_at = ?, updated_at = ? WHERE id = ? AND next_run_at = ?",
                    (
                        scheduled_for,
                        job_id,
                        next_run.isoformat(),
                        now.isoformat(),
                        schedule_id,
                        scheduled_for,
                    ),
                )
                conn.execute("COMMIT")
                return cursor.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def materialise_due(self, now: datetime, job_store: JobStore) -> List[JobRecord]:
        """Create jobs for every due schedule (idempotent per fire)."""
        created: List[JobRecord] = []
        for schedule in self.due_schedules(now):
            job, _created = job_store.enqueue(
                task_type=schedule.task_type,
                payload=dict(schedule.payload),
                tenant_id=schedule.tenant_id,
                tenant_slug=schedule.tenant_slug,
                idempotency_key=f"{schedule.name}:{schedule.next_run_at}",
                scopes=list(schedule.scopes),
                actor="scheduler",
            )
            if self.mark_run(schedule.id, job.id, schedule.next_run_at, now):
                created.append(job)
        return created
