import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from agentic_rag_platform.auth.passwords import hash_password, verify_password
from agentic_rag_platform.auth.rate_limit import RateLimiter
from agentic_rag_platform.auth.service import AuthService, Principal
from agentic_rag_platform.auth.store import ROLE_SCOPES, AppDbStore
from agentic_rag_platform.config import ConfigurationError, PlatformSettings

SECRET = "test-secret-at-least-32-characters-long"  # pragma: allowlist secret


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


class PasswordTests(unittest.TestCase):
    def test_argon2_hash_and_verify(self):
        hashed = hash_password("correct horse battery staple")

        self.assertNotIn("correct horse", hashed)
        self.assertTrue(verify_password("correct horse battery staple", hashed))
        self.assertFalse(verify_password("wrong", hashed))


class LocalAuthTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.settings = _settings(self._tmp.name)
        self.service = AuthService(self.settings)
        self.tenant = self.service.store.create_tenant("acme", "Acme Corp")
        self.user = self.service.store.create_user(
            "owner@acme.test", hash_password("s3cret-password")
        )
        self.service.store.set_membership(self.user.id, self.tenant.id, "owner")

    def tearDown(self):
        self._tmp.cleanup()

    def test_login_and_bearer_principal(self):
        pair = self.service.authenticate_password("owner@acme.test", "s3cret-password")

        principal = self.service.principal_from_bearer(pair["access_token"])

        self.assertEqual(principal.email, "owner@acme.test")
        self.assertEqual(principal.tenant_slug, "acme")
        self.assertEqual(principal.roles, ["owner"])
        self.assertEqual(principal.auth_type, "jwt")

    def test_maintainer_role_is_ingestor_plus_monitor_read(self):
        # Milestone 12 #2 adds Studio agents:create/test/read on top.
        self.assertEqual(
            ROLE_SCOPES["maintainer"],
            ROLE_SCOPES["ingestor"]
            | {"monitor:read", "agents:create", "agents:test", "agents:read"},
        )
        user = self.service.store.create_user(
            "maintainer@acme.test", hash_password("maintainer-password")
        )
        self.service.store.set_membership(user.id, self.tenant.id, "maintainer")
        pair = self.service.authenticate_password("maintainer@acme.test", "maintainer-password")
        principal = self.service.principal_from_bearer(pair["access_token"])

        self.assertEqual(principal.roles, ["maintainer"])
        self.assertEqual(
            principal.scopes,
            {
                "tasks:create",
                "tasks:read",
                "jobs:cancel",
                "tenants:ingest",
                "monitor:read",
                "agents:create",
                "agents:test",
                "agents:read",
            },
        )

    def test_issue_session_mints_working_pair(self):
        pair = self.service.issue_session(self.user)

        principal = self.service.principal_from_bearer(pair["access_token"])
        self.assertEqual(principal.email, "owner@acme.test")
        rotated = self.service.refresh(pair["refresh_token"])
        self.assertNotEqual(rotated["refresh_token"], pair["refresh_token"])

    def test_issue_session_rejects_inactive_user(self):
        from dataclasses import replace

        inactive = replace(self.user, is_active=False)
        with self.assertRaises(ValueError):
            self.service.issue_session(inactive)

    def test_issue_session_rejected_in_oidc_mode(self):
        oidc_service = AuthService(_settings(self._tmp.name, mode="oidc"))
        with self.assertRaises(ValueError):
            oidc_service.issue_session(self.user)

    def test_wrong_password_rejected(self):
        with self.assertRaises(ValueError):
            self.service.authenticate_password("owner@acme.test", "wrong")

    def test_refresh_rotates_and_logout_revokes(self):
        pair = self.service.authenticate_password("owner@acme.test", "s3cret-password")

        rotated = self.service.refresh(pair["refresh_token"])
        self.assertNotEqual(rotated["refresh_token"], pair["refresh_token"])
        with self.assertRaises(ValueError):
            self.service.refresh(pair["refresh_token"])  # old token rotated out

        self.service.logout(rotated["refresh_token"])
        with self.assertRaises(ValueError):
            self.service.refresh(rotated["refresh_token"])

    def test_tenant_header_mismatch_forbidden(self):
        pair = self.service.authenticate_password("owner@acme.test", "s3cret-password")

        with self.assertRaises(PermissionError):
            self.service.principal_from_bearer(pair["access_token"], tenant_header="other")

    def test_reader_role_scopes_are_least_privilege(self):
        reader = self.service.store.create_user(
            "reader@acme.test", hash_password("reader-password-1")
        )
        self.service.store.set_membership(reader.id, self.tenant.id, "reader")

        pair = self.service.authenticate_password("reader@acme.test", "reader-password-1")
        principal = self.service.principal_from_bearer(pair["access_token"])

        self.assertEqual(principal.roles, ["reader"])
        self.assertEqual(
            principal.scopes, {"tasks:create", "tasks:read", "jobs:read", "agents:read"}
        )
        self.assertNotIn("jobs:cancel", principal.scopes)
        self.assertNotIn("monitor:read", principal.scopes)

    def test_invalid_role_rejected(self):
        with self.assertRaises(ValueError):
            self.service.store.set_membership(self.user.id, self.tenant.id, "superuser")

    def test_api_key_scopes_and_revocation(self):
        _record, raw = self.service.store.create_api_key(self.tenant.id, "ci", ["tasks:create"])

        principal = self.service.principal_from_api_key(raw)

        self.assertEqual(principal.tenant_id, self.tenant.id)
        self.assertEqual(principal.scopes, {"tasks:create"})
        self.assertEqual(principal.auth_type, "api_key")

        self.service.store.revoke_api_key(_record.id)
        with self.assertRaises(ValueError):
            self.service.principal_from_api_key(raw)


class OidcModeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.settings = _settings(self._tmp.name, mode="oidc")
        self.tenant = AppDbStore(self.settings.app_db_file)
        self.store = self.tenant
        self.store.init_db()
        self.tenant_record = self.store.create_tenant("acme", "Acme Corp")

    def tearDown(self):
        self._tmp.cleanup()

    def test_oidc_claims_link_existing_user_and_password_login_disabled(self):
        user = self.store.create_user("person@acme.test", hash_password("unused-pw"))
        self.store.set_membership(user.id, self.tenant_record.id, "reader")

        class FakeVerifier:
            def verify(self, _token):
                return {"sub": "oidc-sub-1", "email": "person@acme.test"}

        service = AuthService(self.settings, oidc_verifier=FakeVerifier())
        principal = service.principal_from_bearer("any-token")

        self.assertEqual(principal.auth_type, "oidc")
        self.assertEqual(principal.tenant_slug, "acme")
        linked = self.store.get_user_by_external("oidc", "oidc-sub-1")
        self.assertIsNotNone(linked)
        self.assertEqual(linked.id, user.id)

        with self.assertRaises(ValueError):
            service.authenticate_password("person@acme.test", "unused-pw")

    def test_oidc_unverified_email_rejected_only_when_required(self):
        user = self.store.create_user("person@acme.test", hash_password("unused-pw"))
        self.store.set_membership(user.id, self.tenant_record.id, "reader")

        strict_settings = _settings(self._tmp.name, mode="oidc", oidc_require_email_verified=True)

        class UnverifiedVerifier:
            def verify(self, _token):
                return {
                    "sub": "oidc-sub-1",
                    "email": "person@acme.test",
                    "email_verified": False,
                }

        strict = AuthService(strict_settings, oidc_verifier=UnverifiedVerifier())
        with self.assertRaises(ValueError):
            strict.principal_from_bearer("any-token")
        self.assertIsNone(self.store.get_user_by_external("oidc", "oidc-sub-1"))

        class VerifiedVerifier:
            def verify(self, _token):
                return {
                    "sub": "oidc-sub-1",
                    "email": "person@acme.test",
                    "email_verified": True,
                }

        verified = AuthService(strict_settings, oidc_verifier=VerifiedVerifier())
        principal = verified.principal_from_bearer("any-token")
        self.assertEqual(principal.tenant_slug, "acme")

        # Already-linked subject: no email claim needed on later logins.
        class LinkedVerifier:
            def verify(self, _token):
                return {"sub": "oidc-sub-1"}

        linked = AuthService(strict_settings, oidc_verifier=LinkedVerifier())
        self.assertEqual(linked.principal_from_bearer("any-token").tenant_slug, "acme")

    def test_oidc_jit_provisions_new_user(self):
        class FakeVerifier:
            def verify(self, _token):
                return {"sub": "oidc-sub-2", "email": "new@acme.test", "name": "New Person"}

        service = AuthService(self.settings, oidc_verifier=FakeVerifier())
        principal = service.principal_from_bearer("any-token")

        self.assertEqual(principal.auth_type, "oidc")
        self.assertIsNone(principal.tenant_id)
        created = self.store.get_user_by_external("oidc", "oidc-sub-2")
        self.assertIsNotNone(created)
        self.assertIsNone(created.password_hash)


class SettingsAndDependencyTests(unittest.TestCase):
    def test_accelerator_profile_fails_closed(self):
        with self.assertRaises(ConfigurationError):
            PlatformSettings(deployment_profile="accelerator", auth_mode="disabled")
        with self.assertRaises(ConfigurationError):
            PlatformSettings(
                deployment_profile="accelerator",
                auth_mode="local",
                auth_jwt_secret="x" * 32,
                rate_limit_requests_per_minute=0,
                rate_limit_store="memory",
            )
        # The demo-only default model key must be explicitly replaced.
        with self.assertRaises(ConfigurationError):
            PlatformSettings(
                deployment_profile="accelerator",
                auth_mode="local",
                auth_jwt_secret="x" * 32,
                rate_limit_requests_per_minute=120,
                rate_limit_store="sqlite",
            )
        settings = PlatformSettings(
            deployment_profile="accelerator",
            auth_mode="local",
            auth_jwt_secret="x" * 32,
            rate_limit_requests_per_minute=120,
            rate_limit_store="sqlite",
            local_model_api_key="explicit-pilot-key",  # pragma: allowlist secret
        )
        self.assertEqual(settings.deployment_profile, "accelerator")

    def test_accelerator_oidc_requires_email_verified_unless_override(self):
        # R3: accelerator + oidc/hybrid fails closed without
        # OIDC_REQUIRE_EMAIL_VERIFIED=true; the explicit documented-risk
        # override starts but logs a loud warning.
        base = {
            "deployment_profile": "accelerator",
            "rate_limit_requests_per_minute": 120,
            "rate_limit_store": "sqlite",
            "local_model_api_key": "explicit-pilot-key",  # pragma: allowlist secret
            "oidc_issuer_url": "https://idp.example.test",
            "oidc_audience": "agentic-rag",
        }
        for mode in ("oidc", "hybrid"):
            kwargs = dict(base, auth_mode=mode)
            if mode == "hybrid":
                kwargs["auth_jwt_secret"] = "x" * 32
            with self.assertRaises(ConfigurationError, msg=mode):
                PlatformSettings(**kwargs)
            # Verified flag satisfies the gate.
            verified = PlatformSettings(**kwargs, oidc_require_email_verified=True)
            self.assertTrue(verified.oidc_require_email_verified, mode)
            # Documented-risk override satisfies it with a warning.
            with self.assertLogs("agentic_rag_platform.config", level="WARNING") as logs:
                overridden = PlatformSettings(
                    **kwargs, accelerator_allow_unverified_oidc_email=True
                )
            self.assertTrue(overridden.accelerator_allow_unverified_oidc_email, mode)
            self.assertTrue(
                any("ACCELERATOR_ALLOW_UNVERIFIED_OIDC_EMAIL" in line for line in logs.output),
                logs.output,
            )
        # Demo profile is not gated (dev-only posture unchanged).
        demo = PlatformSettings(
            auth_mode="oidc",
            oidc_issuer_url="https://idp.example.test",
            oidc_audience="agentic-rag",
        )
        self.assertFalse(demo.oidc_require_email_verified)

    def test_token_budget_blocks_over_cap_tenant(self):
        from agentic_rag_platform import api
        from agentic_rag_platform.storage.request_metrics import (
            initialize_metrics_store,
            record_request,
        )

        with self.assertRaises(ConfigurationError):
            PlatformSettings(tenant_daily_token_cap=-1)

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "metrics.sqlite3"
            initialize_metrics_store(db)
            record_request(
                "usage-1",
                "POST",
                "/api/v1/query",
                200,
                1.0,
                path=db,
                tenant_id="t1",
                tokens_in=20,
                tokens_out=0,
            )
            record_request(
                "unmeasured-1",
                "POST",
                "/api/v1/query",
                200,
                1.0,
                path=db,
                tenant_id="t2",
            )
            env = {"TENANT_DAILY_TOKEN_CAP": "10", "TELEMETRY_DB_FILE": str(db)}
            principal = Principal(
                user_id="u1",
                email="a@b.test",
                tenant_id="t1",
                tenant_slug="acme",
                roles=["owner"],
                scopes={"*"},
                auth_type="jwt",
            )
            with patch.dict("os.environ", env, clear=False):
                with self.assertRaises(HTTPException) as caught:
                    api._enforce_token_budget(principal)
                self.assertEqual(caught.exception.status_code, 429)

                unmeasured_only = Principal(
                    user_id="u2",
                    email="c@b.test",
                    tenant_id="t2",
                    tenant_slug="globex",
                    roles=["owner"],
                    scopes={"*"},
                    auth_type="jwt",
                )
                api._enforce_token_budget(unmeasured_only)  # soft cap: must not raise

    def test_local_mode_requires_jwt_secret(self):
        with self.assertRaises(ConfigurationError):
            PlatformSettings(auth_mode="local", auth_jwt_secret=None)
        with self.assertRaises(ConfigurationError):
            PlatformSettings(auth_mode="oidc", oidc_issuer_url=None, oidc_audience=None)
        with self.assertRaises(ConfigurationError):
            PlatformSettings(auth_mode="bogus")

    def test_disabled_mode_principal_is_anonymous(self):
        from agentic_rag_platform import api

        with tempfile.TemporaryDirectory() as directory:
            env = {"AUTH_MODE": "disabled", "APP_DB_FILE": str(Path(directory) / "app.sqlite3")}
            with patch.dict("os.environ", env, clear=False):
                principal = api.get_principal(SimpleNamespace(headers={}))
        self.assertEqual(principal.auth_type, "anonymous")
        self.assertIn("*", principal.scopes)

    def test_require_scopes_enforced(self):
        from agentic_rag_platform import api

        dep = api.require_scopes("tasks:create")
        limited = Principal(
            user_id="u1",
            email="a@b.test",
            tenant_id="t1",
            tenant_slug="acme",
            roles=[],
            scopes={"tasks:read"},
            auth_type="api_key",
        )
        with self.assertRaises(HTTPException) as caught:
            dep(limited)
        self.assertEqual(caught.exception.status_code, 403)

    def test_require_scopes_uses_and_semantics(self):
        from agentic_rag_platform import api

        dep = api.require_scopes("tasks:read", "jobs:read")
        partial = Principal(
            user_id="u1",
            email="a@b.test",
            tenant_id="t1",
            tenant_slug="acme",
            roles=["reader"],
            scopes={"tasks:read"},
            auth_type="jwt",
        )
        with self.assertRaises(HTTPException) as caught:
            dep(partial)
        self.assertEqual(caught.exception.status_code, 403)

        full = Principal(
            user_id="u1",
            email="a@b.test",
            tenant_id="t1",
            tenant_slug="acme",
            roles=["reader"],
            scopes={"tasks:read", "jobs:read"},
            auth_type="jwt",
        )
        self.assertIs(dep(full), full)

    def test_monitor_and_ingestor_cannot_read_jobs(self):
        from agentic_rag_platform import api

        dep = api.require_scopes("jobs:read")
        for role in ("monitor", "ingestor"):
            principal = Principal(
                user_id="u1",
                email="a@b.test",
                tenant_id="t1",
                tenant_slug="acme",
                roles=[role],
                scopes=set(ROLE_SCOPES[role]),
                auth_type="jwt",
            )
            with self.assertRaises(HTTPException) as caught:
                dep(principal)
            self.assertEqual(caught.exception.status_code, 403, role)

        reader = Principal(
            user_id="u2",
            email="r@b.test",
            tenant_id="t1",
            tenant_slug="acme",
            roles=["reader"],
            scopes=set(ROLE_SCOPES["reader"]),
            auth_type="jwt",
        )
        self.assertIs(dep(reader), reader)

    def test_missing_credentials_rejected_when_enabled(self):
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


class RateLimiterTests(unittest.TestCase):
    def test_window_limit_and_expiry(self):
        limiter = RateLimiter()
        self.assertTrue(limiter.allow("k", 2, now=1000.0))
        self.assertTrue(limiter.allow("k", 2, now=1001.0))
        self.assertFalse(limiter.allow("k", 2, now=1002.0))
        self.assertTrue(limiter.allow("other", 2, now=1002.0))
        self.assertTrue(limiter.allow("k", 2, now=1061.0))

    def test_zero_limit_disables(self):
        self.assertTrue(RateLimiter().allow("k", 0, now=1000.0))

    def test_postgres_limiter_shared_across_instances(self):
        from agentic_rag_platform.auth.rate_limit import PostgresRateLimiter

        class FakeCursor:
            def __init__(self, conn):
                self._conn = conn
                self._one = None

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, sql, params=()):
                if sql.startswith("CREATE TABLE") and self._conn.fail_create:
                    raise RuntimeError("permission denied for schema public")
                if "to_regclass" in sql:
                    self._one = ("rate_hits",)
                elif sql.startswith("SELECT count FROM rate_hits"):
                    self._one = (self._conn.counts.get(tuple(params), 0),)
                elif sql.startswith("INSERT INTO rate_hits"):
                    key = tuple(params)
                    self._conn.counts[key] = self._conn.counts.get(key, 0) + 1
                elif sql.startswith("DELETE FROM rate_hits"):
                    cutoff = params[0]
                    self._conn.counts = {
                        k: v for k, v in self._conn.counts.items() if k[1] >= cutoff
                    }

            def fetchone(self):
                return self._one

        class FakePgConn:
            def __init__(self, fail_create=False):
                self.counts = {}
                self.fail_create = fail_create

            def cursor(self):
                return FakeCursor(self)

            def commit(self):
                pass

            def rollback(self):
                pass

            def close(self):
                pass

        shared = FakePgConn()
        first = PostgresRateLimiter("dsn", connection_factory=lambda: shared)
        second = PostgresRateLimiter("dsn", connection_factory=lambda: shared)

        self.assertTrue(first.allow("k", 2, now=60000.0))
        self.assertTrue(second.allow("k", 2, now=60010.0))
        self.assertFalse(first.allow("k", 2, now=60020.0))
        self.assertTrue(second.allow("k", 2, now=60061.0))

        # Least-privilege runtime role: CREATE denied, table pre-provisioned.
        restricted = FakePgConn(fail_create=True)
        app_limiter = PostgresRateLimiter("dsn", connection_factory=lambda: restricted)
        self.assertTrue(app_limiter.allow("k", 5, now=60000.0))

    def test_sqlite_limiter_shared_across_instances(self):
        from agentic_rag_platform.auth.rate_limit import SqliteRateLimiter

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "app.sqlite3"
            first = SqliteRateLimiter(db)
            second = SqliteRateLimiter(db)

            self.assertTrue(first.allow("user@x.test:/login", 2, now=60000.0))
            self.assertTrue(second.allow("user@x.test:/login", 2, now=60010.0))
            self.assertFalse(first.allow("user@x.test:/login", 2, now=60020.0))
            self.assertTrue(second.allow("user@x.test:/login", 2, now=60061.0))


class CliTests(unittest.TestCase):
    def test_provision_then_authenticate(self):
        from agentic_rag_platform.auth.cli import main

        with tempfile.TemporaryDirectory() as directory:
            env = {
                "AUTH_MODE": "local",
                "AUTH_JWT_SECRET": SECRET,
                "APP_DB_FILE": str(Path(directory) / "app.sqlite3"),
            }
            with patch.dict("os.environ", env, clear=False):
                with patch.object(
                    sys,
                    "argv",
                    ["agentic-rag-auth", "create-tenant", "--slug", "acme", "--name", "Acme"],
                ):
                    main()
                with patch.object(
                    sys,
                    "argv",
                    [
                        "agentic-rag-auth",
                        "create-user",
                        "--email",
                        "owner@acme.test",
                        "--password",
                        "s3cret-password",
                        "--tenant-slug",
                        "acme",
                        "--role",
                        "owner",
                    ],
                ):
                    main()
                service = AuthService(_settings(directory))
                pair = service.authenticate_password("owner@acme.test", "s3cret-password")
        self.assertIn("access_token", pair)


if __name__ == "__main__":
    unittest.main()
