"""Version single-source + diagram/lockfile pins (Milestone 11 #10).

- OpenAPI version comes from package metadata / pyproject (no
  hardcoded "1.2.0" drift); pyproject carries the release line.
- README's embedded mermaid block is identical to the canonical
  docs/assets/architecture.mmd source.
- The dependency-locking decision is recorded in deploy docs.
"""

import re
import tomllib
import unittest
from importlib import metadata
from pathlib import Path

import agentic_rag_platform
from agentic_rag_platform.api import app

ROOT = Path(__file__).resolve().parents[2]


def _pyproject_version() -> str:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


class VersionSingleSourceTests(unittest.TestCase):
    def test_openapi_version_equals_package_version(self):
        try:
            expected = metadata.version("agentic-rag-platform")
        except metadata.PackageNotFoundError:
            expected = _pyproject_version()
        self.assertEqual(app.version, expected)
        self.assertTrue(
            _pyproject_version().startswith("0.4.0"),
            f"pyproject version should track the next release line: {_pyproject_version()}",
        )
        self.assertNotEqual(app.version, "1.2.0")

    def test_package_dunder_version_matches_distribution(self):
        # R1: __version__ derives from metadata/pyproject (never a
        # hardcoded literal) and agrees with the OpenAPI version.
        try:
            expected = metadata.version("agentic-rag-platform")
        except metadata.PackageNotFoundError:
            expected = _pyproject_version()
        self.assertEqual(agentic_rag_platform.__version__, expected)
        self.assertEqual(agentic_rag_platform.__version__, app.version)


class DiagramPinTests(unittest.TestCase):
    def test_readme_diagram_matches_asset_source(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        match = re.search(r"```mermaid\n(.*?)```", readme, re.DOTALL)
        self.assertIsNotNone(match)
        asset_lines = [
            line
            for line in (ROOT / "docs" / "assets" / "architecture.mmd")
            .read_text(encoding="utf-8")
            .splitlines()
            if not line.startswith("%%")
        ]
        asset_body = "\n".join(asset_lines).strip()
        self.assertEqual(match.group(1).strip(), asset_body)

    def test_lockfile_decision_recorded_in_deploy_docs(self):
        deploy_readme = (ROOT / "deploy" / "README.md").read_text(encoding="utf-8")
        self.assertIn("Dependency locking decision", deploy_readme)
        self.assertIn("Revisit triggers", deploy_readme)


if __name__ == "__main__":
    unittest.main()
