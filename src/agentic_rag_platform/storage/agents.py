"""Agent registry store (Milestone 12 #1): app-DB backed, immutable versions.

Tables: `agents` (identity + current-version pointer per tenant/name) and
`agent_versions` (immutable spec JSON + checksum + status per version).
Transitions go through the lifecycle table in `domain.agents` and are
audited via the existing `AppDbStore.audit` helper (metadata only — spec
bodies never enter the audit log). Publishing/rollback pointer moves are
item #6 operations; this store owns the records they move between.
"""

import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, List, Optional

from ..domain.agents import (
    AgentSpec,
    AgentSpecError,
    AgentStatus,
    compute_checksum,
    validate_publisher_not_creator,
    validate_transition,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    current_version TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, name)
);
CREATE TABLE IF NOT EXISTS agent_versions (
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    checksum TEXT NOT NULL,
    status TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    created_by TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, name, version)
);
CREATE INDEX IF NOT EXISTS idx_agent_versions_tenant_name
    ON agent_versions(tenant_id, name);
CREATE TABLE IF NOT EXISTS agent_sandbox_runs (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    checksum TEXT NOT NULL,
    status TEXT NOT NULL,
    report_json TEXT NOT NULL,
    actor TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_sandbox_runs_tenant_name_version
    ON agent_sandbox_runs(tenant_id, name, version);
"""


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class AgentRecord:
    tenant_id: str
    name: str
    version: str
    checksum: str
    status: AgentStatus
    spec: AgentSpec
    created_by: Optional[str]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class SandboxRunRecord:
    """One persisted sandbox evaluation (Milestone 12 #5 evidence)."""

    id: str
    tenant_id: str
    name: str
    version: str
    checksum: str
    status: str  # "passed" | "failed" | "budget_blocked"
    report: dict
    actor: Optional[str]
    created_at: str


class AgentRegistryStore:
    """Tenant-scoped agent definitions. Versions are immutable once stored."""

    def __init__(self, path: Path | str, *, audit_store: Any = None) -> None:
        self.path = Path(path)
        self._audit_store = audit_store

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def init_db(self) -> None:
        with closing(sqlite3.connect(self.path, timeout=10)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(_SCHEMA)
            connection.commit()

    def _audit(
        self, action: str, *, tenant_id: str, user_id: Optional[str], metadata: dict
    ) -> None:
        if self._audit_store is not None:
            self._audit_store.audit(action, tenant_id=tenant_id, user_id=user_id, metadata=metadata)

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> AgentRecord:
        return AgentRecord(
            tenant_id=row["tenant_id"],
            name=row["name"],
            version=row["version"],
            checksum=row["checksum"],
            status=AgentStatus(row["status"]),
            spec=AgentSpec.model_validate_json(row["spec_json"]),
            created_by=row["created_by"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_version(
        self, tenant_id: str, spec: AgentSpec, *, created_by: Optional[str] = None
    ) -> AgentRecord:
        """Store a new immutable version. (tenant, name, version) must be fresh;
        the same spec content under an existing version is rejected, never
        silently overwritten."""
        if compute_checksum(spec) != spec.checksum:
            raise AgentSpecError(f"checksum mismatch for {spec.name}@{spec.version}")
        now = _now_iso()
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO agent_versions"
                    " (tenant_id, name, version, checksum, status, spec_json,"
                    "  created_by, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        tenant_id,
                        spec.name,
                        spec.version,
                        spec.checksum,
                        spec.status.value,
                        spec.model_dump_json(),
                        created_by,
                        now,
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO agents (tenant_id, name, current_version, created_at, updated_at)"
                    " VALUES (?, ?, NULL, ?, ?)"
                    " ON CONFLICT(tenant_id, name) DO UPDATE SET updated_at = excluded.updated_at",
                    (tenant_id, spec.name, now, now),
                )
        except sqlite3.IntegrityError as error:
            raise AgentSpecError(
                f"agent version {spec.name}@{spec.version} already exists for tenant "
                f"{tenant_id!r}; versions are immutable — create a new version"
            ) from error
        self._audit(
            "agent.version_created",
            tenant_id=tenant_id,
            user_id=created_by,
            metadata={"agent": spec.name, "version": spec.version, "checksum": spec.checksum},
        )
        record = self.get_version(tenant_id, spec.name, spec.version)
        if record is None:  # pragma: no cover - just inserted above
            raise AgentSpecError("inserted agent version vanished")
        return record

    def get_version(self, tenant_id: str, name: str, version: str) -> Optional[AgentRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM agent_versions WHERE tenant_id = ? AND name = ? AND version = ?",
                (tenant_id, name, version),
            ).fetchone()
        return self._record_from_row(row) if row else None

    def list_versions(self, tenant_id: str, name: str) -> List[AgentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_versions WHERE tenant_id = ? AND name = ?"
                " ORDER BY created_at, version",
                (tenant_id, name),
            ).fetchall()
        return [self._record_from_row(r) for r in rows]

    def list_agents(self, tenant_id: str) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name FROM agents WHERE tenant_id = ? ORDER BY name", (tenant_id,)
            ).fetchall()
        return [r["name"] for r in rows]

    def list_current_published(self) -> List[AgentRecord]:
        """All current-pointer versions with published status (hydration seam, #6)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT v.* FROM agents a"
                " JOIN agent_versions v"
                " ON v.tenant_id = a.tenant_id AND v.name = a.name"
                " AND v.version = a.current_version"
                " WHERE v.status = 'published'"
                " ORDER BY v.tenant_id, v.name"
            ).fetchall()
        return [self._record_from_row(r) for r in rows]

    def get_current_version(self, tenant_id: str, name: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT current_version FROM agents WHERE tenant_id = ? AND name = ?",
                (tenant_id, name),
            ).fetchone()
        return row["current_version"] if row else None

    def transition(
        self,
        tenant_id: str,
        name: str,
        version: str,
        target: AgentStatus,
        *,
        actor: Optional[str] = None,
        break_glass_reason: Optional[str] = None,
    ) -> AgentRecord:
        """Move one version through the lifecycle; illegal moves fail closed.

        Publishing (target ``published``) additionally enforces creator !=
        approver (Milestone 12 #2 separation of duties) unless a deployment
        break-glass reason is supplied; the override is recorded in audit
        metadata (boolean only -- the reason text stays out of the audit log
        until the item #6 publish service defines its handling).
        """
        record = self.get_version(tenant_id, name, version)
        if record is None:
            raise AgentSpecError(f"unknown agent version {name}@{version} for tenant {tenant_id!r}")
        validate_transition(record.status, target)
        if target == AgentStatus.PUBLISHED:
            validate_publisher_not_creator(
                record.created_by, actor, break_glass_reason=break_glass_reason
            )
        if target == AgentStatus.PENDING_APPROVAL:
            # Publish gate (Milestone 12 #5, Phase 0 D6 strict): the
            # latest sandbox run for this exact version checksum must
            # have passed before the version may enter approval.
            latest = self.latest_sandbox_run(tenant_id, name, version)
            if (
                latest is None
                or latest.checksum != record.spec.checksum
                or latest.status != "passed"
            ):
                raise AgentSpecError(
                    "publish gate: a passed sandbox run for this version "
                    "is required before pending_approval"
                )
        new_spec = record.spec.model_copy(update={"status": target})
        # Recompute checksum over the transitioned payload (status is part of
        # the canonical spec), storing the new immutable row content.
        object.__setattr__(new_spec, "checksum", "")
        new_spec = AgentSpec.model_validate(new_spec.model_dump(mode="json"))
        now = _now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE agent_versions SET status = ?, spec_json = ?, checksum = ?, updated_at = ?"
                " WHERE tenant_id = ? AND name = ? AND version = ? AND status = ?",
                (
                    target.value,
                    new_spec.model_dump_json(),
                    new_spec.checksum,
                    now,
                    tenant_id,
                    name,
                    version,
                    record.status.value,
                ),
            )
            if cursor.rowcount != 1:
                raise AgentSpecError(f"concurrent transition on {name}@{version}; reload and retry")
        self._audit(
            "agent.transition",
            tenant_id=tenant_id,
            user_id=actor,
            metadata={
                "agent": name,
                "version": version,
                "from": record.status.value,
                "to": target.value,
                "checksum": new_spec.checksum,
                "break_glass": bool(break_glass_reason),
            },
        )
        updated = self.get_version(tenant_id, name, version)
        if updated is None:  # pragma: no cover - just updated above
            raise AgentSpecError("updated agent version vanished")
        return updated

    def set_current_pointer(
        self, tenant_id: str, name: str, version: str, *, actor: Optional[str] = None
    ) -> None:
        """Move the current-version pointer (item #6 publish/rollback ops call
        this after their gates pass; kept here so the pointer invariant lives
        with the tables). Pointer targets must exist for the tenant."""
        if self.get_version(tenant_id, name, version) is None:
            raise AgentSpecError(f"unknown agent version {name}@{version} for tenant {tenant_id!r}")
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE agents SET current_version = ?, updated_at = ?"
                " WHERE tenant_id = ? AND name = ?",
                (version, now, tenant_id, name),
            )
        self._audit(
            "agent.current_pointer",
            tenant_id=tenant_id,
            user_id=actor,
            metadata={"agent": name, "version": version, "pointer_id": uuid.uuid4().hex},
        )

    # -- sandbox evidence (Milestone 12 #5) ------------------------------------

    @staticmethod
    def _sandbox_from_row(row: sqlite3.Row) -> SandboxRunRecord:
        return SandboxRunRecord(
            id=row["id"],
            tenant_id=row["tenant_id"],
            name=row["name"],
            version=row["version"],
            checksum=row["checksum"],
            status=row["status"],
            report=json.loads(row["report_json"]),
            actor=row["actor"],
            created_at=row["created_at"],
        )

    def record_sandbox_run(
        self,
        tenant_id: str,
        name: str,
        version: str,
        checksum: str,
        status: str,
        report: dict,
        *,
        run_id: Optional[str] = None,
        actor: Optional[str] = None,
    ) -> SandboxRunRecord:
        """Persist one sandbox evidence report, linked to the version checksum."""
        run_id = run_id or uuid.uuid4().hex
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO agent_sandbox_runs"
                " (id, tenant_id, name, version, checksum, status, report_json, actor,"
                "  created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    tenant_id,
                    name,
                    version,
                    checksum,
                    status,
                    json.dumps(report),
                    actor,
                    now,
                ),
            )
        self._audit(
            "agent.sandbox_run",
            tenant_id=tenant_id,
            user_id=actor,
            metadata={"agent": name, "version": version, "status": status, "run_id": run_id},
        )
        record = self.get_sandbox_run(run_id)
        if record is None:  # pragma: no cover - just inserted above
            raise AgentSpecError("inserted sandbox run vanished")
        return record

    def get_sandbox_run(self, run_id: str) -> Optional[SandboxRunRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM agent_sandbox_runs WHERE id = ?", (run_id,)
            ).fetchone()
        return self._sandbox_from_row(row) if row else None

    def list_sandbox_runs(self, tenant_id: str, name: str, version: str) -> List[SandboxRunRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_sandbox_runs"
                " WHERE tenant_id = ? AND name = ? AND version = ?"
                " ORDER BY created_at, id",
                (tenant_id, name, version),
            ).fetchall()
        return [self._sandbox_from_row(r) for r in rows]

    def latest_sandbox_run(
        self, tenant_id: str, name: str, version: str
    ) -> Optional[SandboxRunRecord]:
        runs = self.list_sandbox_runs(tenant_id, name, version)
        return runs[-1] if runs else None
