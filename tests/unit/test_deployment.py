"""Deployment core unit tests (Milestone 6 #3): env forcing/validation,
the fake model fixture heuristics, and the smoke client flow."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from agentic_rag_platform import deployment, deployment_smoke


def _load_fake_server():
    path = Path(__file__).resolve().parents[2] / "scripts" / "fake_model_server.py"
    spec = importlib.util.spec_from_file_location("fake_model_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EffectiveEnvTests(unittest.TestCase):
    def test_forces_accelerator_topology_and_defaults(self):
        effective, notes = deployment.build_effective_env(
            {
                "AUTH_MODE": "local",
                "DEPLOYMENT_PROFILE": "demo",
                "VECTOR_STORE": "pinecone",
                "RATE_LIMIT_PER_MINUTE": "0",
                "RATE_LIMIT_STORE": "memory",
                "LOCAL_MODEL_API_KEY": "pilot-key",  # pragma: allowlist secret
            }
        )
        self.assertEqual(effective["DEPLOYMENT_PROFILE"], "accelerator")
        self.assertEqual(effective["VECTOR_STORE"], "pgvector")
        self.assertEqual(effective["RATE_LIMIT_PER_MINUTE"], "120")
        self.assertEqual(effective["RATE_LIMIT_STORE"], "postgres")
        self.assertTrue(notes)

    def test_merge_process_secrets_overlays_secret_keys_only(self):
        process_env = {"AUTH_JWT_SECRET": "from-process-env"}  # pragma: allowlist secret
        with patch.dict(os.environ, process_env, clear=False):
            merged = deployment.merge_process_secrets(
                {"AUTH_JWT_SECRET": "from-file", "AUTH_MODE": "local"}  # pragma: allowlist secret
            )
        self.assertEqual(merged["AUTH_JWT_SECRET"], "from-process-env")
        self.assertEqual(merged["AUTH_MODE"], "local")

    def test_refuses_default_model_key(self):
        with self.assertRaises(deployment.DeploymentError):
            deployment.build_effective_env(
                {"LOCAL_MODEL_API_KEY": "local-token-bypass"}  # pragma: allowlist secret
            )  # pragma: allowlist secret

    def test_validate_env_refuses_default_postgres_password(self):
        effective, _ = deployment.build_effective_env(
            {
                "AUTH_MODE": "local",
                "AUTH_JWT_SECRET": "x" * 32,
                "POSTGRES_PASSWORD": "dev-only-change-me",  # pragma: allowlist secret
                "POSTGRES_OWNER_DSN": "postgresql://rag_owner:pw@postgres:5432/db",  # pragma: allowlist secret
                "POSTGRES_DSN": "postgresql://rag_app:pw@postgres:5432/db",  # pragma: allowlist secret
                "LOCAL_MODEL_API_KEY": "pilot-key",  # pragma: allowlist secret
            }
        )
        with self.assertRaises(deployment.DeploymentError):
            deployment.validate_env(effective)


class SeedUserArgTests(unittest.TestCase):
    def test_password_passed_in_equals_form(self):
        # Regression (golden-path flake): token_urlsafe passwords can
        # start with '-', which argparse misreads as a flag when the
        # password is a separate argv token.
        from types import SimpleNamespace

        from agentic_rag_platform import deployment_compose

        calls = []

        def fake_run_compose(args, **kwargs):
            calls.append(list(args))
            return SimpleNamespace(stdout="")

        password = "-leading-dash-secret"  # pragma: allowlist secret
        with patch.object(deployment_compose, "run_compose", fake_run_compose):
            deployment_compose.seed_user(
                "env", "compose", {}, "user@acme.test", password, "acme", "admin"
            )
        create_args = calls[-1]
        self.assertIn(f"--password={password}", create_args)
        self.assertNotIn("--password", create_args)


class CiCorpusTests(unittest.TestCase):
    def test_copies_fixture_when_no_local_corpus(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = root / "tests/fixtures/ci-corpus/sample-corpus/employee-handbook.txt"
            fixture.parent.mkdir(parents=True)
            fixture.write_text("24 days of annual leave", encoding="utf-8")

            deployment._ensure_ci_corpus(root)

            copied = root / "data_source/sample-corpus/employee-handbook.txt"
            self.assertTrue(copied.exists())
            self.assertIn("24 days", copied.read_text(encoding="utf-8"))

    def test_existing_local_corpus_is_untouched(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "data_source/sample-corpus/employee-handbook.txt"
            existing.parent.mkdir(parents=True)
            existing.write_text("sentinel local corpus", encoding="utf-8")

            deployment._ensure_ci_corpus(root)

            self.assertEqual(existing.read_text(encoding="utf-8"), "sentinel local corpus")


class FakeModelTests(unittest.TestCase):
    def test_critic_prompt_gets_pass_verdict(self):
        fake = _load_fake_server()
        payload = {"messages": [{"role": "user", "content": "unsupported_claims must be []"}]}
        verdict = fake.fake_completion(payload)
        self.assertIn('"groundedness": true', verdict)

    def test_leave_question_gets_canned_grounded_answer(self):
        fake = _load_fake_server()
        payload = {"messages": [{"role": "user", "content": "How much annual leave?"}]}
        self.assertIn("24 days", fake.fake_completion(payload))

    def test_poison_smoke_marker_returns_500_over_http(self):
        import json
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer

        fake = _load_fake_server()
        server = ThreadingHTTPServer(("127.0.0.1", 0), fake.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"

            def post(content):
                request = urllib.request.Request(
                    base,
                    data=json.dumps(
                        {"model": "fake-model", "messages": [{"role": "user", "content": content}]}
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                return urllib.request.urlopen(request, timeout=5)

            with self.assertRaises(urllib.error.HTTPError) as caught:
                post("poison-smoke this request must fail")
            self.assertEqual(caught.exception.code, 500)

            with post("How much annual leave?") as response:
                body = json.loads(response.read().decode())
            self.assertIn("24 days", body["choices"][0]["message"]["content"])
        finally:
            server.shutdown()

    def test_malformed_mode(self):
        fake = _load_fake_server()
        payload = {"messages": [{"role": "user", "content": "unsupported_claims"}]}
        with patch.dict(os.environ, {"FAKE_CRITIC_MALFORMED": "1"}):
            self.assertEqual(fake.fake_completion(payload), "critic unavailable")


class SmokeClientTests(unittest.TestCase):
    def test_smoke_flow_with_scripted_responses(self):
        responses = [
            (200, {"access_token": "acme-tok"}),
            (
                200,
                {
                    "generation": "24 days of annual leave",
                    "sources": [{"source": "sample-corpus/employee-handbook.txt"}],
                },
            ),
            (202, {"id": "job-1", "status": "queued"}),
            (
                200,
                {
                    "id": "job-1",
                    "status": "succeeded",
                    "attempts": 1,
                    "result": {"result": {"answer": "24 days"}},
                },
            ),
            (200, {"summary": {"total_requests": 3}, "recent_requests": [{"request_id": "x"}]}),
            (200, {"access_token": "globex-tok"}),
            (404, {"detail": "Job not found."}),
            (200, {"generation": "insufficient evidence", "sources": []}),
        ]
        with patch.object(deployment_smoke, "_http_json", side_effect=responses) as http:
            result = deployment.run_smoke(
                acme_email="owner@acme.test",
                acme_password="acme-pw",  # pragma: allowlist secret
                globex_email="owner@globex.test",
                globex_password="globex-pw",  # pragma: allowlist secret
            )
        self.assertEqual(result["job_id"], "job-1")
        self.assertEqual(http.call_count, len(responses))

    def test_smoke_poison_check_dead_letters_and_lists_events(self):
        responses = [
            (200, {"access_token": "acme-tok"}),
            (
                200,
                {
                    "generation": "24 days",
                    "sources": [{"source": "sample-corpus/employee-handbook.txt"}],
                },
            ),
            (202, {"id": "job-1", "status": "queued"}),
            (
                200,
                {
                    "id": "job-1",
                    "status": "succeeded",
                    "attempts": 1,
                    "result": {"result": {"answer": "24"}},
                },
            ),
            (200, {"summary": {"total_requests": 3}, "recent_requests": [{"request_id": "x"}]}),
            (200, {"access_token": "globex-tok"}),
            (404, {"detail": "Job not found."}),
            (200, {"generation": "insufficient evidence", "sources": []}),
            (202, {"id": "poison-1", "status": "queued"}),
            (200, {"id": "poison-1", "status": "dead_lettered", "attempts": 3}),
            (200, [{"event": "queued"}, {"event": "dead_lettered"}]),
            (200, [{"id": "poison-1", "status": "dead_lettered"}]),
        ]
        with patch.object(deployment_smoke, "_http_json", side_effect=responses) as http:
            result = deployment.run_smoke(
                acme_email="owner@acme.test",
                acme_password="acme-pw",  # pragma: allowlist secret
                globex_email="owner@globex.test",
                globex_password="globex-pw",  # pragma: allowlist secret
                poison_check=True,
            )
        self.assertEqual(http.call_count, len(responses))
        self.assertIn("poison job dead-lettered after retries", result["checks"])


if __name__ == "__main__":
    unittest.main()
