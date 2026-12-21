"""API-first agentic RAG platform."""

from importlib import metadata as _metadata
from pathlib import Path as _Path


def _resolve_version() -> str:
    """Single-source version (Milestone 11 #10, R1 fix): distribution
    metadata first, pyproject fallback for source trees — mirrors
    `api._package_version` so `__version__` and the OpenAPI version
    can never drift from the release line again."""
    try:
        return _metadata.version("agentic-rag-platform")
    except _metadata.PackageNotFoundError:
        pass
    try:
        import tomllib

        pyproject = _Path(__file__).resolve().parents[2] / "pyproject.toml"
        return str(tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"])
    except Exception:  # noqa: BLE001 - version display must never break import
        return "0.0.0+unknown"


__version__ = _resolve_version()
