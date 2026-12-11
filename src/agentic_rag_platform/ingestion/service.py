import argparse
import asyncio
import uuid
from pathlib import Path
from typing import Any, Optional, Tuple

from dotenv import load_dotenv

from ..application.workers import execute_worker
from ..auth.store import AppDbStore
from ..config import ConfigurationError, load_settings
from ..domain.profiles import RetrievalProfile
from ..domain.workers import WorkerRegistry
from ..providers.embeddings import build_embedding_provider
from ..providers.vector_store import build_vector_store
from ..retrieval_profiles import load_profile_by_name, select_profile
from ..storage.active_namespace import (
    ActiveNamespaceStore,
    TenantActiveNamespaceStore,
    tenant_namespace,
)
from .chunkers import build_chunker
from .framework import (
    ActivateCorpusInput,
    ChunkDocumentsInput,
    EmbedChunksInput,
    LoadDocumentsInput,
    UpsertChunksInput,
    _make_vectors,
    _vector_id,
    load_documents,
    register_ingestion_workers,
)

load_dotenv()

__all__ = ["ConfigurationError", "_make_vectors", "_vector_id", "load_documents"]


def promote_staged_namespace(
    vector_store,
    namespace_store: ActiveNamespaceStore,
    staging_namespace: str,
    expected_count: int,
    timeout_seconds: float = 60.0,
) -> None:
    vector_store.wait_for_namespace_count(staging_namespace, expected_count, timeout_seconds)
    namespace_store.promote(staging_namespace)


def _resolve_ingest_context(
    settings: Any, tenant_slug: Optional[str]
) -> Tuple[str, RetrievalProfile, Any]:
    """Resolve (namespace, profile, manifest store) for global or tenant ingest."""
    if not tenant_slug:
        return (
            settings.pinecone_namespace,
            select_profile(settings),
            ActiveNamespaceStore(settings.active_namespace_file),
        )
    store = AppDbStore(settings.app_db_file)
    store.init_db()
    tenant = store.get_tenant_by_slug(tenant_slug)
    if tenant is None:
        raise ConfigurationError(f"Unknown tenant slug: {tenant_slug!r}")
    profile_name = store.get_tenant_profile_name(tenant.id) or settings.retrieval_profile
    profile = load_profile_by_name(settings, profile_name)
    namespace = tenant_namespace(settings.pinecone_namespace, tenant.slug)
    manifest = TenantActiveNamespaceStore(store, tenant.id, profile.profile_id)
    return namespace, profile, manifest


async def _ingest_stages(
    registry: WorkerRegistry, settings: Any, data_dir: Path, staging_namespace: str
) -> int:
    """Compose the staged ingestion workers (Milestone 9 #4)."""
    loaded = await execute_worker(
        registry,
        "load_documents",
        LoadDocumentsInput(
            data_dir=str(data_dir),
            deduplicate_content=settings.ingest_deduplicate_identical_content,
        ),
    )
    if not loaded.documents:
        raise ConfigurationError(f"No supported documents found in DATA_DIR: {data_dir}")
    chunked = await execute_worker(
        registry, "chunk_documents", ChunkDocumentsInput(documents=loaded.documents)
    )
    embedded = await execute_worker(
        registry, "embed_chunks", EmbedChunksInput(chunks=chunked.chunks)
    )
    if not embedded.vectors:
        raise ConfigurationError(f"No searchable text was extracted from DATA_DIR: {data_dir}")
    upserted = await execute_worker(
        registry,
        "upsert_chunks",
        UpsertChunksInput(vectors=embedded.vectors, staging_namespace=staging_namespace),
    )
    activated = await execute_worker(
        registry,
        "activate_corpus",
        ActivateCorpusInput(
            staging_namespace=staging_namespace,
            expected_count=upserted.count,
            timeout_seconds=settings.ingest_validation_timeout_seconds,
        ),
    )
    return activated.count


def ingest(
    tenant_slug: Optional[str] = None, *, worker_registry: Optional[WorkerRegistry] = None
) -> int:
    settings = load_settings()
    if settings.vector_store_backend == "pinecone" and not settings.pinecone_api_key:
        raise ConfigurationError("PINECONE_API_KEY must be configured.")

    data_dir = settings.data_dir.resolve()
    if not data_dir.is_dir():
        raise ConfigurationError(f"DATA_DIR is not an existing directory: {data_dir}")

    namespace, profile, namespace_store = _resolve_ingest_context(settings, tenant_slug)
    staging_namespace = f"{namespace}-staging-{uuid.uuid4().hex}"
    if len(staging_namespace) > 512:
        raise ConfigurationError("PINECONE_NAMESPACE is too long to create a staging namespace.")
    registry = worker_registry or register_ingestion_workers(
        chunker=build_chunker(profile),
        embeddings=build_embedding_provider(profile),
        vector_store=build_vector_store(settings),
        namespace_store=namespace_store,
        index_ready_timeout_seconds=settings.index_ready_timeout_seconds,
        promote_fn=promote_staged_namespace,
    )
    # Sync CLI entry point only: async callers must run ingest() via a
    # threadpool (asyncio.run cannot nest inside a running loop).
    return asyncio.run(_ingest_stages(registry, settings, data_dir, staging_namespace))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    parser.add_argument(
        "--tenant-slug",
        default=None,
        help="Ingest into this tenant's namespace/profile instead of the deployment-global corpus.",
    )
    args = parser.parse_args()
    count = ingest(tenant_slug=args.tenant_slug)
    scope = f"tenant {args.tenant_slug!r}" if args.tenant_slug else "the configured"
    print(f"Ingested {count} chunks into {scope} namespace.")


if __name__ == "__main__":
    main()
