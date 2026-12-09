import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def tenant_namespace(base_namespace: str, tenant_slug: str) -> str:
    """Derive the per-tenant vector namespace from the deployment base."""
    slug = tenant_slug.strip().lower()
    if not _SLUG_PATTERN.match(slug):
        raise ValueError(f"Invalid tenant slug: {tenant_slug!r}")
    namespace = f"{base_namespace}-{slug}"
    if len(namespace) > 512:
        raise ValueError("Derived tenant namespace exceeds 512 characters.")
    return namespace


class ConfigurationError(RuntimeError):
    pass


class ActiveNamespaceStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def read(self, fallback: str) -> str:
        if not self.path.exists():
            return fallback
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ConfigurationError(
                f"Could not read the active corpus manifest: {self.path}"
            ) from error
        namespace = data.get("namespace") if isinstance(data, dict) else None
        if not isinstance(namespace, str) or not namespace.strip():
            raise ConfigurationError(f"Active corpus manifest has no valid namespace: {self.path}")
        return namespace.strip()

    def promote(self, namespace: str) -> None:
        if not namespace or not namespace.strip() or len(namespace) > 512:
            raise ValueError("A valid Pinecone namespace is required.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f"{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump({"namespace": namespace}, temporary_file)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            temporary_path.replace(self.path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


class TenantActiveNamespaceStore:
    """DB-backed per-tenant active-corpus manifest (Milestone 4c).

    Duck-types the file store's read/promote interface so ingestion and
    RetrievalService work unchanged against either backend.
    """

    def __init__(self, app_store: Any, tenant_id: str, profile_id: str = "") -> None:
        self._store = app_store
        self._tenant_id = tenant_id
        self._profile_id = profile_id

    def read(self, fallback: str) -> str:
        record = self._store.get_active_corpus(self._tenant_id)
        return record.namespace if record is not None else fallback

    def promote(self, namespace: str) -> None:
        if not namespace or not namespace.strip() or len(namespace) > 512:
            raise ValueError("A valid namespace is required.")
        self._store.set_active_corpus(self._tenant_id, namespace.strip(), self._profile_id)
