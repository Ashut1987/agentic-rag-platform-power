"""Milestone 12 #2: Studio scopes acceptance tests.

Covers the plan #2 gate: maintainer create/test/read, reader read-only,
ingestor/monitor unchanged, owner/admin ``*`` passthrough for
publish/disable, SoD rejection at the publish transition, and
unauthenticated 401 in auth-enabled modes.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from agentic_rag_platform.auth.passwords import hash_password
from agentic_rag_platform.auth.service import AuthService, Principal
from agentic_rag_platform.auth.store import ROLE_SCOPES, VALID_ROLES
from agentic_rag_platform.config import PlatformSettings
from agentic_rag_platform.conformance import dummy_agent_spec
from agentic_rag_platform.domain.agents import (
    AgentSpecError,
    AgentStatus,
    validate_publisher_not_creator,
)
from agentic_rag_platform.storage.agents import AgentRegistryStore

SECRET = "test-secret-at-least-32-characters-long"  # pragma: allowlist secret

AGENT_SCOPES = {"agents:create", "agents:test", "agents:read", "agents:publish", "agents:disable"}


def _settings(directory, *, mode="local", **overrides):
    values = {
        "app_db_file": Path(directory) / "app.sqlite3",
        "auth_mode": mode,
        "auth_jwt_secret": SECRET,
        "oidc_issuer_url": "https://idp.example.test" if mode in ("oidc", "hybrid") else None,
        "oidc_audience": "agentic-rag" if mode in ("oidc", "hybrid") else None,
    }
    values.update(overrides)
    return PlatformSettings(**values)


def _principal_for_role(role):
    return Principal(
        user_id=f"user-{role}",
        email=f"{role}@acme.test",
        tenant_id="tenant-1",
        tenant_slug="acme",
        roles=[role],
        scopes=set(ROLE_SCOPES[role]),
        auth_type="jwt",
    )


class StudioScopeMappingTests(unittest.TestCase):
    def test_closed_role_enum_unchanged(self):
        self.assertEqual(
            VALID_ROLES, {"owner", "admin", "ingestor", "maintainer", "reader", "monitor"}
        )

    def test_maintainer_gains_create_test_read_only(self):
        scopes = ROLE_SCOPES["maintainer"]
        self.assertTrue({"agents:create", "agents:test", "agents:read"}.issubset(scopes))
        self.assertNotIn("agents:publish", scopes)
        self.assertNotIn("agents:disable", scopes)
        # Pre-Studio maintainer definition preserved underneath the additions.
        self.assertEqual(
            scopes,
            {"tasks:create", "tasks:read", "jobs:cancel", "tenants:ingest", "monitor:read"}
            | {"agents:create", "agents:test", "agents:read"},
        )

    def test_reader_is_agents_read_only(self):
        scopes = ROLE_SCOPES["reader"]
        self.assertEqual(scopes, {"tasks:create", "tasks:read", "jobs:read", "agents:read"})
        for scope in ("agents:create", "agents:test", "agents:publish", "agents:disable"):
            self.assertNotIn(scope, scopes)

    def test_ingestor_and_monitor_unchanged(self):
        self.assertEqual(
            ROLE_SCOPES["ingestor"],
            {"tasks:create", "tasks:read", "jobs:cancel", "tenants:ingest"},
        )
        self.assertEqual(ROLE_SCOPES["monitor"], {"monitor:read", "tasks:read"})
        for role in ("ingestor", "monitor"):
            self.assertFalse(ROLE_SCOPES[role] & AGENT_SCOPES, role)

    def test_owner_admin_keep_wildcard_and_no_named_role_holds_publish(self):
        for role in ("owner", "admin"):
            self.assertEqual(ROLE_SCOPES[role], {"*"})
        for role in VALID_ROLES - {"owner", "admin"}:
            self.assertNotIn("agents:publish", ROLE_SCOPES[role], role)
            self.assertNotIn("agents:disable", ROLE_SCOPES[role], role)

    def test_authenticated_principals_carry_studio_scopes(self):
        with tempfile.TemporaryDirectory() as directory:
            service = AuthService(_settings(directory))
            tenant = service.store.create_tenant("acme", "Acme Corp")
            for role in ("maintainer", "reader"):
                user = service.store.create_user(
                    f"{role}@acme.test", hash_password(f"{role}-password-1")
                )
                service.store.set_membership(user.id, tenant.id, role)
                pair = service.authenticate_password(f"{role}@acme.test", f"{role}-password-1")
                principal = service.principal_from_bearer(pair["access_token"])
                self.assertEqual(principal.scopes, ROLE_SCOPES[role], role)
                self.assertEqual(principal.tenant_slug, "acme")


class StudioRequireScopesTests(unittest.TestCase):
    def _dep(self, *scopes):
        from agentic_rag_platform import api

        return api.require_scopes(*scopes)

    def test_maintainer_passes_create_test_read_and_semantics(self):
        principal = _principal_for_role("maintainer")
        combined = self._dep("agents:create", "agents:test")
        self.assertIs(combined(principal), principal)
        self.assertIs(self._dep("agents:read")(principal), principal)

    def test_maintainer_and_reader_cannot_publish_or_disable(self):
        for role in ("maintainer", "reader", "ingestor", "monitor"):
            principal = _principal_for_role(role)
            for scope in ("agents:publish", "agents:disable"):
                with self.assertRaises(HTTPException) as caught:
                    self._dep(scope)(principal)
                self.assertEqual(caught.exception.status_code, 403, f"{role} {scope}")

    def test_reader_cannot_create_or_test(self):
        principal = _principal_for_role("reader")
        for scope in ("agents:create", "agents:test"):
            with self.assertRaises(HTTPException) as caught:
                self._dep(scope)(principal)
            self.assertEqual(caught.exception.status_code, 403, scope)

    def test_wildcard_passthrough_for_owner_admin(self):
        combined = self._dep("agents:publish", "agents:disable")
        for role in ("owner", "admin"):
            principal = _principal_for_role(role)
            self.assertIs(combined(principal), principal)

    def test_unauthenticated_rejected_401_in_auth_mode(self):
        from agentic_rag_platform import api

        with tempfile.TemporaryDirectory() as directory:
            env = {
                "AUTH_MODE": "local",
                "AUTH_JWT_SECRET": SECRET,
                "APP_DB_FILE": str(Path(directory) / "app.sqlite3"),
            }
            with patch.dict("os.environ", env, clear=False):
                with self.assertRaises(HTTPException) as caught:
                    api.get_principal(SimpleNamespace(headers={}))
        self.assertEqual(caught.exception.status_code, 401)


class CreatorApproverSeparationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = AgentRegistryStore(Path(self._tmp.name) / "agents.sqlite3")
        self.store.init_db()

    def tearDown(self):
        self._tmp.cleanup()

    def _walk_to_pending_approval(self, version, created_by="creator-1", **publish_kwargs):
        self.store.create_version(
            "tenant-a", dummy_agent_spec(version=version), created_by=created_by
        )
        for target in (AgentStatus.VALIDATING, AgentStatus.SANDBOX):
            self.store.transition("tenant-a", "support_qa", version, target, actor=created_by)
        # Milestone 12 #5 publish gate: entering pending_approval requires
        # a passed sandbox run for this exact (sandbox-status) checksum.
        sandbox_record = self.store.get_version("tenant-a", "support_qa", version)
        self.store.record_sandbox_run(
            "tenant-a",
            "support_qa",
            version,
            sandbox_record.spec.checksum,
            "passed",
            {"status": "passed"},
            actor=created_by,
        )
        self.store.transition(
            "tenant-a", "support_qa", version, AgentStatus.PENDING_APPROVAL, actor=created_by
        )
        return self.store.transition(
            "tenant-a",
            "support_qa",
            version,
            AgentStatus.PUBLISHED,
            **publish_kwargs,
        )

    def test_creator_cannot_publish_own_version(self):
        with self.assertRaises(AgentSpecError) as caught:
            self._walk_to_pending_approval("1.0.0", created_by="creator-1", actor="creator-1")
        self.assertIn("separation of duties", str(caught.exception))
        # Rejected publish leaves the version in pending_approval.
        record = self.store.get_version("tenant-a", "support_qa", "1.0.0")
        self.assertEqual(record.status, AgentStatus.PENDING_APPROVAL)

    def test_different_approver_can_publish(self):
        record = self._walk_to_pending_approval("1.0.0", created_by="creator-1", actor="approver-2")
        self.assertEqual(record.status, AgentStatus.PUBLISHED)

    def test_break_glass_reason_allows_creator_publish_but_empty_does_not(self):
        with self.assertRaises(AgentSpecError):
            self._walk_to_pending_approval(
                "1.1.0", created_by="creator-1", actor="creator-1", break_glass_reason=""
            )
        record = self._walk_to_pending_approval(
            "1.2.0",
            created_by="creator-1",
            actor="creator-1",
            break_glass_reason="deployment-configured exception",
        )
        self.assertEqual(record.status, AgentStatus.PUBLISHED)

    def test_helper_unknown_identities_pass(self):
        # No identity pair to compare: system rows / anonymous disabled-mode
        # actor. Pinned semantics; item #6/#7 publish paths must always
        # supply a real creator + actor.
        validate_publisher_not_creator(None, "approver-2")
        validate_publisher_not_creator("creator-1", None)
        validate_publisher_not_creator(None, None)
        validate_publisher_not_creator("creator-1", "approver-2")


if __name__ == "__main__":
    unittest.main()
