"""Compose environment parity (Milestone 6 #1/#3).

The api and worker share settings via the `x-common-env` YAML anchor;
this test is the structural guard that fails if a settings-bearing key
ever exists on only one side again (the Milestone 5 worker bug).
"""

import subprocess
import sys
import unittest
from pathlib import Path

import yaml

REQUIRED_SHARED_KEYS = {
    "AUTH_MODE",
    "DEPLOYMENT_PROFILE",
    "AUTH_JWT_SECRET",
    "APP_DB_FILE",
    "VECTOR_STORE",
    "POSTGRES_DSN",
    "RATE_LIMIT_PER_MINUTE",
    "RATE_LIMIT_STORE",
    "TENANT_DAILY_TOKEN_CAP",
    "JOB_DEADLINE_SECONDS",
    "JOB_TOKEN_BUDGET",
    "JOB_MAX_LLM_CALLS",
    "ALERT_WEBHOOK_URL",
    "ALERT_LEASE_SPIKE_THRESHOLD",
    "ALERT_STALL_AFTER_SECONDS",
    "JOB_PAYLOAD_RETENTION_DAYS",
    "LOCAL_MODEL_BASE_URL",
    "LOCAL_MODEL_API_KEY",
    "GENERATOR_MODEL",
    "CRITIC_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "CRITIC_TIMEOUT_SECONDS",
    "MAX_QUERY_REWRITES",
    "RETRIEVAL_PROFILE",
    "RETRIEVAL_PROFILES_FILE",
    "EMBEDDING_MODEL",
    "TELEMETRY_DB_FILE",
    "OIDC_ISSUER_URL",
    "OIDC_AUDIENCE",
    "OIDC_JWKS_URI",
    "OIDC_REQUIRE_EMAIL_VERIFIED",
}


def _environment(compose: dict, service: str) -> dict:
    env = compose["services"][service]["environment"]
    if isinstance(env, list):  # KEY=VALUE list form
        parsed = {}
        for item in env:
            key, _, value = item.partition("=")
            parsed[key] = value
        return parsed
    return dict(env or {})


def _requirement_lines(path: Path) -> set:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


class RequirementsParityTests(unittest.TestCase):
    """requirements-api.txt (generated, Milestone 11 #1) /
    requirements-ui.txt are subsets of requirements.txt; a dep added
    to only one silently ships missing from an image (caught live by
    the golden path, Milestone 8 #5). The generator drift check pins
    the api subset to exactly requirements.txt minus its denylist."""

    def test_split_requirement_files_are_subsets_of_full(self):
        root = Path(__file__).resolve().parents[2]
        full = _requirement_lines(root / "requirements.txt")
        for name in ("requirements-api.txt", "requirements-ui.txt"):
            subset = _requirement_lines(root / name)
            self.assertTrue(subset <= full, f"{name} not subset: {sorted(subset - full)}")

    def test_base_deps_come_from_generated_api_subset_and_extras_split(self):
        """Milestone 11 #6: base dynamic deps read requirements-api.txt;
        [test] is torch/streamlit-free, [dev] restores the full stack."""
        import re
        import tomllib

        root = Path(__file__).resolve().parents[2]
        data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        dynamic = data["tool"]["setuptools"]["dynamic"]["dependencies"]["file"]
        self.assertEqual(dynamic, ["requirements-api.txt"])

        def names(extra):
            found = set()
            for spec in data["project"]["optional-dependencies"][extra]:
                match = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)", spec)
                found.add(match.group(1).lower())
            return found

        full_stack = {"streamlit", "sentence-transformers", "langchain-huggingface"}
        self.assertFalse(names("test") & full_stack, names("test") & full_stack)
        self.assertTrue(full_stack <= names("dev"))
        self.assertTrue({"pytest", "ruff"} <= names("test"))

    def test_requirements_api_matches_generator(self):
        """requirements-api.txt is generated (Milestone 11 #1): drift
        between requirements.txt and the committed subset fails here."""
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            [sys.executable, str(root / "scripts" / "generate_requirements_api.py"), "--check"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class ComposeParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "deploy" / "compose.yaml"
        cls.compose = yaml.safe_load(path.read_text(encoding="utf-8"))

    def test_worker_environment_is_subset_of_api_with_equal_values(self):
        api_env = _environment(self.compose, "api")
        worker_env = _environment(self.compose, "worker")

        self.assertTrue(
            REQUIRED_SHARED_KEYS <= set(worker_env), REQUIRED_SHARED_KEYS - set(worker_env)
        )
        for key, value in worker_env.items():
            self.assertIn(key, api_env, key)
            self.assertEqual(api_env[key], value, key)
