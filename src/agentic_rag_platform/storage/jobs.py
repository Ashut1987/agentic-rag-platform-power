"""Durable job queue store (Milestone 4d).

SQLite-backed queue with the same semantics planned for Postgres
(claim with lease, SKIP LOCKED equivalent via BEGIN IMMEDIATE).
Payloads are task requests (may contain user text): they are retained
only until terminal state plus the store's own lifecycle — callers
should treat the app DB as sensitive at rest. Results are stored as
JSON (TaskResponse dumps).
"""

import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_ts(value: Any) -> Optional[datetime]:
    """Parse an ISO timestamp for age comparisons (Milestone 11 #9).

    Lexicographic string comparison misorders mixed UTC offsets;
    parse to an aware datetime instead (naive values assumed UTC).
    Unparseable values return None (callers treat as not-old/simple
    keep-data behaviour rather than purging on a guess).
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


@dataclass(frozen=True)
class JobRecord:
    id: str
    tenant_id: Optional[str]
    tenant_slug: Optional[str]
    user_id: Optional[str]
    email: Optional[str]
    task_type: str
    payload: Dict[str, Any]
    status: str
    result: Optional[Dict[str, Any]]
    error: Optional[str]
    attempts: int
    max_attempts: int
    idempotency_key: Optional[str]
    cancel_requested: bool
    scopes: List[str]
    created_at: str
    started_at: Optional[str]
    finished_at: Optional[str]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    tenant_id TEXT,
    tenant_slug TEXT,
    user_id TEXT,
    email TEXT,
    task_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    result_json TEXT,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    idempotency_key TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    scopes_json TEXT NOT NULL DEFAULT '[]',
    worker_id TEXT,
    lease_expires_at TEXT,
    next_attempt_at TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS jobs_idempotency_unique
    ON jobs(tenant_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS jobs_status_created_idx ON jobs(status, created_at);
CREATE TABLE IF NOT EXISTS job_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    tenant_id TEXT,
    event TEXT NOT NULL,
    actor TEXT NOT NULL,
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS job_events_job_idx ON job_events(job_id, id);
"""


class JobStore:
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
            columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
            if columns and "scopes_json" not in columns:
                connection.execute(
                    "ALTER TABLE jobs ADD COLUMN scopes_json TEXT NOT NULL DEFAULT '[]'"
                )
            connection.commit()

    @staticmethod
    def _from_row(row: sqlite3.Row) -> JobRecord:
        data = dict(row)
        payload = json.loads(data.pop("payload_json"))
        result_json = data.pop("result_json")
        result = json.loads(result_json) if result_json else None
        scopes_json = data.pop("scopes_json", "[]")
        data.pop("worker_id", None)
        data.pop("lease_expires_at", None)
        data.pop("next_attempt_at", None)
        data["cancel_requested"] = bool(data["cancel_requested"])
        return JobRecord(payload=payload, result=result, scopes=json.loads(scopes_json), **data)

    @staticmethod
    def _insert_event(conn, job_id, tenant_id, event, actor, detail=None) -> None:
        conn.execute(
            "INSERT INTO job_events (job_id, tenant_id, event, actor, detail_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (job_id, tenant_id, event, actor, json.dumps(detail or {}), _now_iso()),
        )

    def enqueue(
        self,
        *,
        task_type: str,
        payload: Dict[str, Any],
        tenant_id: Optional[str] = None,
        tenant_slug: Optional[str] = None,
        user_id: Optional[str] = None,
        email: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        max_attempts: int = 3,
        scopes: Optional[List[str]] = None,
        actor: str = "api",
    ) -> tuple[JobRecord, bool]:
        job_id = uuid.uuid4().hex
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if idempotency_key is not None:
                    existing = conn.execute(
                        "SELECT * FROM jobs WHERE tenant_id IS ? AND idempotency_key = ?",
                        (tenant_id, idempotency_key),
                    ).fetchone()
                    if existing is not None:
                        conn.execute("COMMIT")
                        return self._from_row(existing), False
                conn.execute(
                    "INSERT INTO jobs (id, tenant_id, tenant_slug, user_id, email, task_type,"
                    " payload_json, status, attempts, max_attempts, idempotency_key, created_at,"
                    " scopes_json)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', 0, ?, ?, ?, ?)",
                    (
                        job_id,
                        tenant_id,
                        tenant_slug,
                        user_id,
                        email,
                        task_type,
                        json.dumps(payload),
                        max_attempts,
                        idempotency_key,
                        _now_iso(),
                        json.dumps(sorted(scopes) if scopes else []),
                    ),
                )
                self._insert_event(
                    conn, job_id, tenant_id, "queued", actor, {"task_type": task_type}
                )
                row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                conn.execute("COMMIT")
                return self._from_row(row), True
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def purge_terminal_payloads(
        self, older_than_days: int, *, now_iso: Optional[str] = None
    ) -> int:
        """Scrub payload/result from terminal jobs older than the window.

        Keeps status/counts/error for audit while removing prompt and
        answer text (ADR 0002 prerequisite). Per-tenant retention
        (Milestone 8 #1): a tenant's persisted `retention_days`
        overrides the deployment-global window when set; tenants
        without one (and tenant-less jobs) use the global window.
        Returns rows scrubbed.
        """
        now = datetime.fromisoformat(now_iso) if now_iso else datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        cutoffs: Dict[int, datetime] = {}

        def _cutoff(days: int) -> datetime:
            if days not in cutoffs:
                cutoffs[days] = now - timedelta(days=days)
            return cutoffs[days]

        def _is_older(finished_at: Any, days: int) -> bool:
            parsed = _parse_ts(finished_at)
            return parsed is not None and parsed < _cutoff(days)

        with self._connect() as conn:
            retentions: Dict[str, int] = {}
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'tenants'"
                )
            }
            if tables:
                columns = {row[1] for row in conn.execute("PRAGMA table_info(tenants)")}
                if "retention_days" in columns:
                    retentions = {
                        row[0]: int(row[1])
                        for row in conn.execute(
                            "SELECT id, retention_days FROM tenants WHERE retention_days IS NOT NULL"
                        )
                    }
            rows = conn.execute(
                "SELECT id, tenant_id, finished_at FROM jobs"
                " WHERE status IN ('succeeded', 'failed', 'cancelled', 'dead_lettered')"
                " AND finished_at IS NOT NULL"
                " AND (payload_json <> '{}' OR result_json IS NOT NULL)"
            ).fetchall()
            scrub_ids = [
                row["id"]
                for row in rows
                if _is_older(row["finished_at"], retentions.get(row["tenant_id"], older_than_days))
            ]
            if scrub_ids:
                cursor = conn.executemany(
                    "UPDATE jobs SET payload_json = '{}', result_json = NULL WHERE id = ?",
                    [(job_id,) for job_id in scrub_ids],
                )
                scrubbed = cursor.rowcount
            else:
                scrubbed = 0
            # Audit events outlive payloads by 30 days per tenant retention
            # (Milestone 8 #4), then are deleted with the same cadence.
            event_rows = conn.execute(
                "SELECT id, tenant_id, finished_at FROM jobs"
                " WHERE status IN ('succeeded', 'failed', 'cancelled', 'dead_lettered')"
                " AND finished_at IS NOT NULL"
            ).fetchall()
            event_delete_ids = [
                row["id"]
                for row in event_rows
                if _is_older(
                    row["finished_at"], retentions.get(row["tenant_id"], older_than_days) + 30
                )
            ]
            if event_delete_ids:
                conn.executemany(
                    "DELETE FROM job_events WHERE job_id = ?",
                    [(job_id,) for job_id in event_delete_ids],
                )
            return scrubbed

    def reap_expired_leases(self) -> int:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                rows = conn.execute(
                    "SELECT id, attempts, max_attempts, tenant_id FROM jobs"
                    " WHERE status = 'running' AND lease_expires_at IS NOT NULL"
                    " AND lease_expires_at < ?",
                    (now,),
                ).fetchall()
                for row in rows:
                    if row["attempts"] >= row["max_attempts"]:
                        conn.execute(
                            "UPDATE jobs SET status = 'dead_lettered', finished_at = ?,"
                            " error = COALESCE(error, 'Worker lease expired.'), worker_id = NULL"
                            " WHERE id = ?",
                            (now, row["id"]),
                        )
                        self._insert_event(
                            conn,
                            row["id"],
                            row["tenant_id"],
                            "dead_lettered",
                            "worker",
                            {"attempt": row["attempts"], "reason": "lease_expired"},
                        )
                    else:
                        conn.execute(
                            "UPDATE jobs SET status = 'queued', worker_id = NULL,"
                            " lease_expires_at = NULL, next_attempt_at = NULL WHERE id = ?",
                            (row["id"],),
                        )
                        self._insert_event(
                            conn,
                            row["id"],
                            row["tenant_id"],
                            "retry",
                            "worker",
                            {"attempt": row["attempts"], "reason": "lease_expired"},
                        )
                conn.execute("COMMIT")
                return len(rows)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def claim_one(self, worker_id: str, lease_seconds: float = 300) -> Optional[JobRecord]:
        now = datetime.now(timezone.utc)
        lease_expires = (now + timedelta(seconds=lease_seconds)).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE status = 'queued'"
                    " AND (next_attempt_at IS NULL OR next_attempt_at <= ?)"
                    " ORDER BY created_at LIMIT 1",
                    (now.isoformat(),),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                conn.execute(
                    "UPDATE jobs SET status = 'running', attempts = attempts + 1,"
                    " worker_id = ?, lease_expires_at = ?, started_at = COALESCE(started_at, ?)"
                    " WHERE id = ?",
                    (worker_id, lease_expires, now.isoformat(), row["id"]),
                )
                self._insert_event(
                    conn,
                    row["id"],
                    row["tenant_id"],
                    "claimed",
                    worker_id,
                    {"attempt": row["attempts"] + 1},
                )
                updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (row["id"],)).fetchone()
                conn.execute("COMMIT")
                return self._from_row(updated)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def heartbeat(self, job_id: str, worker_id: str, lease_seconds: float) -> bool:
        lease_expires = (datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET lease_expires_at = ? WHERE id = ? AND worker_id = ?"
                " AND status = 'running'",
                (lease_expires, job_id, worker_id),
            )
            return cursor.rowcount == 1

    def is_cancel_requested(self, job_id: str) -> bool:
        record = self.get(job_id)
        return bool(record and record.cancel_requested)

    def complete(self, job_id: str, worker_id: str, result: Dict[str, Any]) -> Optional[JobRecord]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT cancel_requested FROM jobs WHERE id = ? AND worker_id = ?",
                (job_id, worker_id),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None
            tenant_row = conn.execute(
                "SELECT tenant_id FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row["cancel_requested"]:
                conn.execute(
                    "UPDATE jobs SET status = 'cancelled', finished_at = ? WHERE id = ?",
                    (_now_iso(), job_id),
                )
                self._insert_event(
                    conn, job_id, tenant_row["tenant_id"], "cancelled", worker_id, {}
                )
            else:
                conn.execute(
                    "UPDATE jobs SET status = 'succeeded', result_json = ?, error = NULL,"
                    " finished_at = ? WHERE id = ?",
                    (json.dumps(result, default=str), _now_iso(), job_id),
                )
                self._insert_event(
                    conn, job_id, tenant_row["tenant_id"], "succeeded", worker_id, {}
                )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            conn.execute("COMMIT")
            return self._from_row(updated)

    def fail(
        self,
        job_id: str,
        worker_id: str,
        error: str,
        *,
        retry_delay_seconds: float = 0,
        force_terminal: bool = False,
    ) -> Optional[JobRecord]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT attempts, max_attempts, cancel_requested, tenant_id FROM jobs"
                " WHERE id = ? AND worker_id = ?",
                (job_id, worker_id),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None
            now = _now_iso()
            if row["cancel_requested"]:
                conn.execute(
                    "UPDATE jobs SET status = 'cancelled', finished_at = ? WHERE id = ?",
                    (now, job_id),
                )
                self._insert_event(conn, job_id, row["tenant_id"], "cancelled", worker_id, {})
            elif force_terminal:
                conn.execute(
                    "UPDATE jobs SET status = 'failed', error = ?, finished_at = ? WHERE id = ?",
                    (error, now, job_id),
                )
                self._insert_event(
                    conn,
                    job_id,
                    row["tenant_id"],
                    "failed",
                    worker_id,
                    {"attempt": row["attempts"]},
                )
            elif row["attempts"] >= row["max_attempts"]:
                # Transient retries exhausted: dead-letter (distinct from
                # deterministic `failed`) so poison jobs are visible and
                # queryable via ?status=dead_lettered (Milestone 8 #4).
                conn.execute(
                    "UPDATE jobs SET status = 'dead_lettered', error = ?, finished_at = ?"
                    " WHERE id = ?",
                    (error, now, job_id),
                )
                self._insert_event(
                    conn,
                    job_id,
                    row["tenant_id"],
                    "dead_lettered",
                    worker_id,
                    {"attempt": row["attempts"]},
                )
            else:
                next_attempt = (
                    datetime.now(timezone.utc) + timedelta(seconds=retry_delay_seconds)
                ).isoformat()
                conn.execute(
                    "UPDATE jobs SET status = 'queued', error = ?, next_attempt_at = ?,"
                    " worker_id = NULL, lease_expires_at = NULL WHERE id = ?",
                    (error, next_attempt, job_id),
                )
                self._insert_event(
                    conn,
                    job_id,
                    row["tenant_id"],
                    "retry",
                    worker_id,
                    {"attempt": row["attempts"]},
                )
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            conn.execute("COMMIT")
            return self._from_row(updated)

    def request_cancel(self, job_id: str, tenant_id: Optional[str] = None) -> Optional[JobRecord]:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND (? IS NULL OR tenant_id IS ?)",
                (job_id, tenant_id, tenant_id),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None
            if row["status"] == "queued":
                conn.execute(
                    "UPDATE jobs SET status = 'cancelled', finished_at = ? WHERE id = ?",
                    (_now_iso(), job_id),
                )
                self._insert_event(conn, job_id, row["tenant_id"], "cancelled", "api", {})
            elif row["status"] == "running":
                conn.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ?", (job_id,))
            updated = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            conn.execute("COMMIT")
            return self._from_row(updated)

    def get(self, job_id: str, tenant_id: Optional[str] = None) -> Optional[JobRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ? AND (? IS NULL OR tenant_id IS ?)",
                (job_id, tenant_id, tenant_id),
            ).fetchone()
        return self._from_row(row) if row else None

    def list_jobs(
        self,
        tenant_id: Optional[str] = None,
        *,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs"
                " WHERE (? IS NULL OR tenant_id IS ?) AND (? IS NULL OR status = ?)"
                " ORDER BY created_at DESC LIMIT ?",
                (tenant_id, tenant_id, status, status, int(limit)),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def list_stalled_running(self, before_iso: str) -> List[Dict[str, Any]]:
        """Running jobs whose lease expired before `before_iso` (health #6)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id AS job_id, tenant_id, lease_expires_at, started_at FROM jobs"
                " WHERE status = 'running' AND lease_expires_at IS NOT NULL"
                " AND lease_expires_at < ? ORDER BY lease_expires_at",
                (before_iso,),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_event(
        self,
        job_id: str,
        tenant_id: Optional[str],
        event: str,
        actor: str,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append one audit event (metadata only; caller redacts detail)."""
        with self._connect() as conn:
            self._insert_event(conn, job_id, tenant_id, event, actor, detail or {})

    def list_events(self, job_id: str, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Audit trail for one job, oldest first, tenant-scoped."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, job_id, tenant_id, event, actor, detail_json, created_at"
                " FROM job_events"
                " WHERE job_id = ? AND (? IS NULL OR tenant_id IS ?)"
                " ORDER BY id ASC",
                (job_id, tenant_id, tenant_id),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "job_id": row["job_id"],
                "tenant_id": row["tenant_id"],
                "event": row["event"],
                "actor": row["actor"],
                "detail": json.loads(row["detail_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
