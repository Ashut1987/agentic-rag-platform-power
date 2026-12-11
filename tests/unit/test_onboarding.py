"""Onboard CLI tests (Milestone 6 #2): approval gate, ledger resume,
evidence-pack redaction. Compose steps are patched at the deployment
core boundary; fingerprinting runs for real on a temp corpus.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_rag_platform import onboarding
from agentic_rag_platform.onboarding import ApprovalRequired, OnboardConfig, run_onboard

JWT_SECRET = "test-jwt-secret-value-0123456789ab"  # pragma: allowlist secret


def _fake_run_compose_factory(work_dir: Path):
    def fake_run_compose(args, **kwargs):
        if "agentic-rag-evaluate" in args:
            report = {
                "profile_id": "bootstrap-general@v1",
                "question_count": 30,
                "metrics": {"recall_at_k": 1.0, "mrr": 1.0},
                "latency_ms": {"p50": 10.0},
            }
            (work_dir / "evaluation-report.json").write_text(json.dumps(report), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return fake_run_compose


class OnboardTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.data_dir = root / "data"
        self.data_dir.mkdir()
        (self.data_dir / "handbook.txt").write_text(
            "Employees receive 24 days of annual leave. " * 20, encoding="utf-8"
        )
        self.work_dir = root / "work"
        self.env_file = root / ".env"
        # Public wiring only on disk; secrets are merged in-memory by the
        # patched load_env_file below (mirrors the deployment core's
        # process-env secret handling — nothing sensitive is written).
        self.env_file.write_text(
            "AUTH_MODE=local\nLOCAL_MODEL_BASE_URL=http://host.docker.internal:11435/v1\n",
            encoding="utf-8",
        )
        fake_secrets = {
            "AUTH_JWT_SECRET": JWT_SECRET,
            "POSTGRES_PASSWORD": "strong-pg-pw",  # pragma: allowlist secret
            "POSTGRES_OWNER_DSN": "postgresql://rag_owner:owner-pw@postgres:5432/agentic_rag",  # pragma: allowlist secret
            "POSTGRES_DSN": "postgresql://rag_app:app-pw@postgres:5432/agentic_rag",  # pragma: allowlist secret
            "LOCAL_MODEL_API_KEY": "pilot-key",  # pragma: allowlist secret
        }
        real_load = onboarding.deployment.load_env_file
        self._load_with_secrets = lambda path: {**real_load(path), **fake_secrets}
        self._patches = [
            patch.object(onboarding.deployment, "load_env_file", self._load_with_secrets),
            # Identity here: the overlay itself is covered in
            # test_deployment; ambient developer env must not leak in.
            patch.object(onboarding.deployment, "merge_process_secrets", lambda values: values),
            patch.object(onboarding.deployment, "probe_model_endpoint", lambda url: None),
            patch.object(onboarding.deployment, "ensure_postgres", lambda *a, **k: None),
            patch.object(onboarding.deployment, "seed_tenant", lambda *a, **k: None),
            patch.object(onboarding.deployment, "seed_user", lambda *a, **k: None),
            patch.object(onboarding.deployment, "ingest_tenant", lambda *a, **k: None),
            patch.object(onboarding.deployment, "apply_grants_and_rls", lambda *a, **k: None),
            patch.object(
                onboarding.deployment,
                "up_stack",
                lambda *a, **k: {"healthy": True, "ready": {"status": "ready"}},
            ),
            patch.object(
                onboarding.deployment,
                "run_compose",
                _fake_run_compose_factory(self.work_dir),
            ),
            patch.object(
                onboarding.deployment,
                "run_smoke",
                lambda **k: {"checks": ["login ok"], "job_id": "job-1"},
            ),
        ]
        for patcher in self._patches:
            patcher.start()

    def tearDown(self):
        for patcher in self._patches:
            patcher.stop()
        self._tmp.cleanup()

    def _config(self, **overrides):
        values = {
            "env_file": self.env_file,
            "data_dir": self.data_dir,
            "work_dir": self.work_dir,
            "owner_password": "owner-secret-pw",  # pragma: allowlist secret
            "peer_password": "peer-secret-pw",  # pragma: allowlist secret
            "approve": True,
            "approved_by": "tester",
        }
        values.update(overrides)
        return OnboardConfig(**values)

    def test_happy_path_writes_redacted_evidence_pack(self):
        run_onboard(
            self._config(
                stake_preset="private-pilot",
                data_classification="internal",
                retention_days=14,
            )
        )

        pack_text = (self.work_dir / "evidence-pack.json").read_text(encoding="utf-8")
        pack = json.loads(pack_text)
        self.assertEqual(pack["tenant_slug"], "acme")
        self.assertTrue(pack["approved"])
        self.assertEqual(pack["evaluation"]["metrics"]["recall_at_k"], 1.0)
        self.assertEqual(pack["smoke_checks"], ["login ok"])
        self.assertEqual(
            pack["tenant_stake"],
            {
                "stake_profile": "private-pilot",
                "data_classification": "internal",
                "retention_days": 14,
                "applied_on": "tenant creation (pre-existing tenants keep stored stake)",
            },
        )
        for secret in [
            JWT_SECRET,
            "owner-secret-pw",
            "peer-secret-pw",
            "owner-pw",
            "app-pw",
            "strong-pg-pw",
        ]:
            self.assertNotIn(secret, pack_text)
        (self.work_dir / "evidence-pack.md").exists()

    def test_approval_gate_stops_before_ingest(self):
        with self.assertRaises(ApprovalRequired):
            run_onboard(self._config(approve=False))

        ledger = json.loads((self.work_dir / "onboard-ledger.json").read_text(encoding="utf-8"))
        self.assertEqual(ledger["stages"]["approve"]["status"], "pending")
        self.assertNotIn("ingest", ledger["stages"])
        self.assertTrue((self.work_dir / "evidence-pack.json").exists())

    def test_resume_skips_completed_stages(self):
        seeded = {
            "stages": {
                stage: {"status": "completed", "at": "2026-12-11T00:00:00+00:00", "detail": ""}
                for stage in [
                    "validate",
                    "postgres",
                    "seed-tenant",
                    "fingerprint",
                    "approve",
                    "ingest",
                ]
            },
            "updated_at": "2026-12-11T00:00:00+00:00",
        }
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / "onboard-ledger.json").write_text(json.dumps(seeded), encoding="utf-8")

        with patch.object(onboarding.deployment, "ingest_tenant") as ingest:
            run_onboard(self._config(approve=False))
        ingest.assert_not_called()


if __name__ == "__main__":
    unittest.main()
