"""App DB store (Milestone 4a): tenants, users, memberships, API keys.

SQLite is the POC/accelerator default (single-host); the schema is
provider-neutral so the same tables move to Postgres (with RLS) when a
deployment adopts the pgvector backend. Refresh tokens and API keys are
stored only as SHA-256 hashes; passwords only as Argon2id hashes.
"""

import hashlib
import json
import re
import secrets
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

_SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")

# Closed role enum + least-privilege scope mapping (Milestone 5 G3).
# owner/admin keep tenant-wide "*" by design; every other role is scoped.
# Studio scopes (Milestone 12 #2): maintainer additionally holds
# agents:create/test/read; reader holds agents:read only (own tenant --
# tenant restriction comes from principal resolution, not the scope string).
# agents:publish / agents:disable are deliberately NOT granted to any named
# role: in the MVP only owner/admin "*" reaches them at the API layer, and
# publish additionally enforces creator != approver (separation of duties;
# see domain.agents.validate_publisher_not_creator).
VALID_ROLES = {"owner", "admin", "ingestor", "maintainer", "reader", "monitor"}
ROLE_SCOPES: Dict[str, set] = {
    "owner": {"*"},
    "admin": {"*"},
    "ingestor": {"tasks:create", "tasks:read", "jobs:cancel", "tenants:ingest"},
    # maintainer = ingestor + monitor:read (pilot operations role)
    # + Studio create/test/read (Milestone 12 #2).
    "maintainer": {
        "tasks:create",
        "tasks:read",
        "jobs:cancel",
        "tenants:ingest",
        "monitor:read",
        "agents:create",
        "agents:test",
        "agents:read",
    },
    "reader": {"tasks:create", "tasks:read", "jobs:read", "agents:read"},
    "monitor": {"monitor:read", "tasks:read"},
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    id TEXT PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    stake_profile TEXT,
    data_classification TEXT,
    retention_days INTEGER
);
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT,
    display_name TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    auth_provider TEXT NOT NULL DEFAULT 'local',
    external_subject TEXT,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS users_external_subject_unique
    ON users(auth_provider, external_subject) WHERE external_subject IS NOT NULL;
CREATE TABLE IF NOT EXISTS memberships (
    user_id TEXT NOT NULL REFERENCES users(id),
    tenant_id TEXT NOT NULL REFERENCES tenants(id),
    role TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, tenant_id)
);
CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES tenants(id),
    name TEXT NOT NULL,
    key_hash TEXT UNIQUE NOT NULL,
    scopes TEXT NOT NULL,
    expires_at TEXT,
    revoked_at TEXT,
    last_used_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS refresh_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(id),
    token_hash TEXT UNIQUE NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tenant_profiles (
    tenant_id TEXT PRIMARY KEY REFERENCES tenants(id),
    profile_name TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS active_corpus (
    tenant_id TEXT PRIMARY KEY REFERENCES tenants(id),
    namespace TEXT NOT NULL,
    profile_id TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    id TEXT PRIMARY KEY,
    tenant_id TEXT,
    user_id TEXT,
    action TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_token(raw_token: str) -> str:
    # SHA-256 is appropriate here: inputs are high-entropy random tokens
    # (API keys/refresh tokens), not passwords.
    # codeql[py/weak-sensitive-data-hashing]
    return hashlib.sha256(raw_token.encode()).hexdigest()


# Closed data-classification levels (Milestone 8 #1; mirrors the IT
# security policy classification in the demo corpus).
DATA_CLASSIFICATIONS = {"public", "internal", "confidential", "restricted"}


@dataclass(frozen=True)
class Tenant:
    id: str
    slug: str
    name: str
    # StakeProfile Phase 1.1 persistence: all optional, NULL = not set
    # (deployment globals apply). See docs/architecture/milestone-8-plan.md.
    stake_profile: Optional[str] = None
    data_classification: Optional[str] = None
    retention_days: Optional[int] = None


@dataclass(frozen=True)
class UserRecord:
    id: str
    email: str
    password_hash: Optional[str]
    display_name: Optional[str]
    is_active: bool
    auth_provider: str = "local"
    external_subject: Optional[str] = None


@dataclass(frozen=True)
class Membership:
    tenant_id: str
    tenant_slug: str
    role: str


@dataclass(frozen=True)
class ActiveCorpusRecord:
    tenant_id: str
    namespace: str
    profile_id: str


@dataclass(frozen=True)
class ApiKeyRecord:
    id: str
    tenant_id: str
    name: str
    scopes: List[str]
    expires_at: Optional[str]
    revoked_at: Optional[str]


class AppDbStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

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
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(_SCHEMA)
            self._ensure_tenant_stake_columns(connection)
            connection.commit()

    @staticmethod
    def _ensure_tenant_stake_columns(connection: sqlite3.Connection) -> None:
        """ALTER-if-missing migration for pre-1.1 app DBs (additive only)."""
        existing = {row[1] for row in connection.execute("PRAGMA table_info(tenants)")}
        additions = {
            "stake_profile": "TEXT",
            "data_classification": "TEXT",
            "retention_days": "INTEGER",
        }
        for column, definition in additions.items():
            if column not in existing:
                connection.execute(f"ALTER TABLE tenants ADD COLUMN {column} {definition}")

    # -- tenants / users / memberships --------------------------------------

    def create_tenant(
        self,
        slug: str,
        name: str,
        *,
        stake_profile: Optional[str] = None,
        data_classification: Optional[str] = None,
        retention_days: Optional[int] = None,
    ) -> Tenant:
        slug = slug.strip().lower()
        if not _SLUG_PATTERN.match(slug):
            raise ValueError("Tenant slug must be lowercase letters, digits, and hyphens.")
        if stake_profile is not None:
            stake_profile = stake_profile.strip()
            if not stake_profile or len(stake_profile) > 80:
                raise ValueError("stake_profile must be a non-empty name of at most 80 chars.")
        if data_classification is not None and data_classification not in DATA_CLASSIFICATIONS:
            raise ValueError(
                f"data_classification must be one of: {', '.join(sorted(DATA_CLASSIFICATIONS))}."
            )
        if retention_days is not None and retention_days < 1:
            raise ValueError("retention_days must be at least 1 when set (NULL = global).")
        tenant = Tenant(
            id=uuid.uuid4().hex,
            slug=slug,
            name=name.strip(),
            stake_profile=stake_profile,
            data_classification=data_classification,
            retention_days=retention_days,
        )
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO tenants"
                    " (id, slug, name, created_at, stake_profile, data_classification, retention_days)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        tenant.id,
                        tenant.slug,
                        tenant.name,
                        _now_iso(),
                        tenant.stake_profile,
                        tenant.data_classification,
                        tenant.retention_days,
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise ValueError(f"Tenant slug {slug!r} already exists.") from error
        return tenant

    def get_tenant_by_slug(self, slug: str) -> Optional[Tenant]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, slug, name, stake_profile, data_classification, retention_days"
                " FROM tenants WHERE slug = ?",
                (slug.strip().lower(),),
            ).fetchone()
        return Tenant(**dict(row)) if row else None

    def list_tenants(self) -> List[Tenant]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, slug, name, stake_profile, data_classification, retention_days"
                " FROM tenants ORDER BY slug"
            ).fetchall()
        return [Tenant(**dict(row)) for row in rows]

    def get_tenant_by_id(self, tenant_id: str) -> Optional[Tenant]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, slug, name, stake_profile, data_classification, retention_days"
                " FROM tenants WHERE id = ?",
                (tenant_id,),
            ).fetchone()
        return Tenant(**dict(row)) if row else None

    def create_user(
        self,
        email: str,
        password_hash: Optional[str],
        display_name: Optional[str] = None,
        *,
        auth_provider: str = "local",
        external_subject: Optional[str] = None,
    ) -> UserRecord:
        email = email.strip().lower()
        user = UserRecord(
            id=uuid.uuid4().hex,
            email=email,
            password_hash=password_hash,
            display_name=display_name,
            is_active=True,
            auth_provider=auth_provider,
            external_subject=external_subject,
        )
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO users (id, email, password_hash, display_name, is_active,"
                    " auth_provider, external_subject, created_at)"
                    " VALUES (?, ?, ?, ?, 1, ?, ?, ?)",
                    (
                        user.id,
                        email,
                        password_hash,
                        display_name,
                        auth_provider,
                        external_subject,
                        _now_iso(),
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise ValueError(f"A user with email {email!r} already exists.") from error
        return user

    def get_user_by_email(self, email: str) -> Optional[UserRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, password_hash, display_name, is_active, auth_provider,"
                " external_subject FROM users WHERE email = ?",
                (email.strip().lower(),),
            ).fetchone()
        return self._user_from_row(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[UserRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, password_hash, display_name, is_active, auth_provider,"
                " external_subject FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return self._user_from_row(row) if row else None

    @staticmethod
    def _user_from_row(row: sqlite3.Row) -> UserRecord:
        data = dict(row)
        data["is_active"] = bool(data["is_active"])
        return UserRecord(**data)

    def get_user_by_external(self, provider: str, subject: str) -> Optional[UserRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, password_hash, display_name, is_active, auth_provider,"
                " external_subject FROM users WHERE auth_provider = ? AND external_subject = ?",
                (provider, subject),
            ).fetchone()
        return self._user_from_row(row) if row else None

    def set_external_subject(self, user_id: str, provider: str, subject: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE users SET auth_provider = ?, external_subject = ? WHERE id = ?",
                (provider, subject, user_id),
            )

    def update_password_hash(self, user_id: str, password_hash: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id)
            )

    def set_membership(self, user_id: str, tenant_id: str, role: str) -> None:
        if role not in VALID_ROLES:
            raise ValueError(
                f"Invalid role {role!r}. Valid roles: {', '.join(sorted(VALID_ROLES))}."
            )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO memberships (user_id, tenant_id, role, created_at) VALUES (?, ?, ?, ?)"
                " ON CONFLICT(user_id, tenant_id) DO UPDATE SET role = excluded.role",
                (user_id, tenant_id, role, _now_iso()),
            )

    def list_memberships(self, user_id: str) -> List[Membership]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT t.id AS tenant_id, t.slug AS tenant_slug, m.role AS role"
                " FROM memberships m JOIN tenants t ON t.id = m.tenant_id"
                " WHERE m.user_id = ? ORDER BY t.slug",
                (user_id,),
            ).fetchall()
        return [Membership(**dict(row)) for row in rows]

    # -- tenant profile + active corpus (M4c isolation) ------------------------

    def set_tenant_profile(self, tenant_id: str, profile_name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO tenant_profiles (tenant_id, profile_name, updated_at)"
                " VALUES (?, ?, ?)"
                " ON CONFLICT(tenant_id) DO UPDATE SET profile_name = excluded.profile_name,"
                " updated_at = excluded.updated_at",
                (tenant_id, profile_name, _now_iso()),
            )

    def get_tenant_profile_name(self, tenant_id: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT profile_name FROM tenant_profiles WHERE tenant_id = ?", (tenant_id,)
            ).fetchone()
        return str(row[0]) if row else None

    def set_active_corpus(self, tenant_id: str, namespace: str, profile_id: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO active_corpus (tenant_id, namespace, profile_id, updated_at)"
                " VALUES (?, ?, ?, ?)"
                " ON CONFLICT(tenant_id) DO UPDATE SET namespace = excluded.namespace,"
                " profile_id = excluded.profile_id, updated_at = excluded.updated_at",
                (tenant_id, namespace, profile_id, _now_iso()),
            )

    def get_active_corpus(self, tenant_id: str) -> Optional[ActiveCorpusRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT tenant_id, namespace, profile_id FROM active_corpus WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        return ActiveCorpusRecord(**dict(row)) if row else None

    # -- API keys --------------------------------------------------------------

    def create_api_key(
        self,
        tenant_id: str,
        name: str,
        scopes: List[str],
        expires_at: Optional[str] = None,
    ) -> tuple[ApiKeyRecord, str]:
        raw_key = "rag_" + secrets.token_urlsafe(32)
        record = ApiKeyRecord(
            id=uuid.uuid4().hex,
            tenant_id=tenant_id,
            name=name,
            scopes=list(scopes),
            expires_at=expires_at,
            revoked_at=None,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO api_keys (id, tenant_id, name, key_hash, scopes, expires_at, revoked_at, last_used_at, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, ?)",
                (
                    record.id,
                    tenant_id,
                    name,
                    hash_token(raw_key),
                    json.dumps(list(scopes)),
                    expires_at,
                    _now_iso(),
                ),
            )
        return record, raw_key

    def get_api_key_by_hash(self, key_hash: str) -> Optional[ApiKeyRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, tenant_id, name, scopes, expires_at, revoked_at"
                " FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["scopes"] = json.loads(data["scopes"])
        return ApiKeyRecord(**data)

    def revoke_api_key(self, key_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE api_keys SET revoked_at = ? WHERE id = ?", (_now_iso(), key_id))

    def touch_api_key(self, key_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE api_keys SET last_used_at = ? WHERE id = ?", (_now_iso(), key_id))

    # -- refresh sessions -------------------------------------------------------

    def create_refresh_session(self, user_id: str, token_hash: str, expires_at: str) -> str:
        session_id = uuid.uuid4().hex
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO refresh_sessions (id, user_id, token_hash, expires_at, revoked_at, created_at)"
                " VALUES (?, ?, ?, ?, NULL, ?)",
                (session_id, user_id, token_hash, expires_at, _now_iso()),
            )
        return session_id

    def get_refresh_session(self, token_hash: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, user_id, expires_at, revoked_at FROM refresh_sessions WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
        return dict(row) if row else None

    def revoke_refresh_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE refresh_sessions SET revoked_at = ? WHERE id = ?",
                (_now_iso(), session_id),
            )

    # -- audit --------------------------------------------------------------------

    def audit(
        self,
        action: str,
        *,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_events (id, tenant_id, user_id, action, metadata_json, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    uuid.uuid4().hex,
                    tenant_id,
                    user_id,
                    action,
                    json.dumps(metadata or {}),
                    _now_iso(),
                ),
            )
