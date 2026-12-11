"""Onboarding facade regression test (Milestone 11 #3b).

`onboarding.py` is now a facade over onboarding_stages /
onboarding_evidence. The facade must re-export the identical
objects and keep the `agentic-rag-onboard` CLI entry working
(`python -m agentic_rag_platform.onboarding --help` as the probe).
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

from agentic_rag_platform import onboarding
from agentic_rag_platform.onboarding_evidence import build_evidence_pack
from agentic_rag_platform.onboarding_stages import (
    STAGES,
    Ledger,
    OnboardConfig,
    OnboardRun,
)

ROOT = Path(__file__).resolve().parents[2]


class OnboardingFacadeTests(unittest.TestCase):
    def test_facade_reexports_identical_objects(self):
        self.assertIs(onboarding.OnboardRun, OnboardRun)
        self.assertIs(onboarding.OnboardConfig, OnboardConfig)
        self.assertIs(onboarding.Ledger, Ledger)
        self.assertEqual(onboarding.STAGES, STAGES)
        self.assertTrue(callable(build_evidence_pack))

    def test_module_cli_help_still_works(self):
        env = dict(os.environ)
        src = str(ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = src if not existing else src + os.pathsep + existing
        result = subprocess.run(
            [sys.executable, "-m", "agentic_rag_platform.onboarding", "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(ROOT),
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--approve", result.stdout)


if __name__ == "__main__":
    unittest.main()
