"""Deployment facade regression test (Milestone 11 #3a).

`deployment.py` is now a facade over deployment_env/compose/smoke/ci
submodules. The facade must re-export the identical objects and the
module CLI (`python -m agentic_rag_platform.deployment
ci-golden-path`) must keep working.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

from agentic_rag_platform import deployment
from agentic_rag_platform.deployment_ci import ci_golden_path as ci_impl
from agentic_rag_platform.deployment_compose import start_accelerator as start_impl
from agentic_rag_platform.deployment_env import DeploymentError as env_error
from agentic_rag_platform.deployment_env import build_effective_env as build_impl
from agentic_rag_platform.deployment_smoke import run_smoke as smoke_impl

ROOT = Path(__file__).resolve().parents[2]


class DeploymentFacadeTests(unittest.TestCase):
    def test_facade_reexports_identical_objects(self):
        self.assertIs(deployment.ci_golden_path, ci_impl)
        self.assertIs(deployment.start_accelerator, start_impl)
        self.assertIs(deployment.run_smoke, smoke_impl)
        self.assertIs(deployment.build_effective_env, build_impl)
        self.assertIs(deployment.DeploymentError, env_error)

    def test_module_cli_ci_golden_path_help_still_works(self):
        env = dict(os.environ)
        src = str(ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = src if not existing else src + os.pathsep + existing
        result = subprocess.run(
            [sys.executable, "-m", "agentic_rag_platform.deployment", "ci-golden-path", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(ROOT),
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ci-golden-path", result.stdout)


if __name__ == "__main__":
    unittest.main()
