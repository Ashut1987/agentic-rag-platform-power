"""Staging-namespace pruning (storage-cost lifecycle).

Ingestion promotes a fresh staging namespace per run and retains the
previous one, so vector storage grows until old namespaces are removed.
This module deletes superseded staging namespaces for a base namespace,
with hard safety rules:

- the currently active namespace (per the active-corpus manifest) is
  never a candidate;
- only ``<base>-staging-*`` namespaces are candidates (the base
  namespace itself and unrelated namespaces are never touched);
- deletion requires an explicit ``execute=True`` (CLI ``--execute``);
  the default is a dry run that only reports candidates.
"""

import argparse
import json
from typing import Any, Dict

from dotenv import load_dotenv

from ..config import ConfigurationError, load_settings
from ..providers.vector_store import build_vector_store
from .active_namespace import ActiveNamespaceStore

load_dotenv()


def prune_namespaces(
    vector_store: Any,
    active_namespace_store: Any,
    base_namespace: str,
    *,
    execute: bool = False,
) -> Dict[str, Any]:
    list_namespaces = getattr(vector_store, "list_namespaces", None)
    delete_namespace = getattr(vector_store, "delete_namespace", None)
    if not callable(list_namespaces) or not callable(delete_namespace):
        raise ConfigurationError(
            "Vector store does not support namespace pruning "
            "(needs list_namespaces/delete_namespace capability)."
        )

    active_namespace = active_namespace_store.read(base_namespace)
    prefix = f"{base_namespace}-staging-"
    candidates = sorted(
        name
        for name in list_namespaces()
        if name != active_namespace and str(name).startswith(prefix)
    )

    deleted: list = []
    if execute:
        for namespace in candidates:
            delete_namespace(namespace)
            deleted.append(namespace)

    return {
        "base_namespace": base_namespace,
        "active_namespace": active_namespace,
        "execute": execute,
        "candidates": candidates,
        "deleted": deleted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delete superseded staging namespaces (dry-run unless --execute)."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete candidate namespaces (default is dry-run).",
    )
    args = parser.parse_args()

    settings = load_settings()
    result = prune_namespaces(
        build_vector_store(settings),
        ActiveNamespaceStore(settings.active_namespace_file),
        settings.pinecone_namespace,
        execute=args.execute,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
