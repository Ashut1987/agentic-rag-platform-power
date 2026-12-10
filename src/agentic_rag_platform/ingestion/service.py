import argparse
import hashlib
import uuid
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple

import docx2txt
import pypdf
from dotenv import load_dotenv
from langchain_core.documents import Document

from ..auth.store import AppDbStore
from ..config import ConfigurationError, load_settings
from ..domain.profiles import RetrievalProfile
from ..providers.embeddings import build_embedding_provider
from ..providers.vector_store import build_vector_store
from ..retrieval_profiles import load_profile_by_name, select_profile
from ..storage.active_namespace import (
    ActiveNamespaceStore,
    TenantActiveNamespaceStore,
    tenant_namespace,
)
from .chunkers import build_chunker

load_dotenv()

__all__ = ["ConfigurationError"]


def _read_document(path: Path, data_dir: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        content = path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".pdf":
        reader = pypdf.PdfReader(str(path))
        content = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix == ".docx":
        content = docx2txt.process(str(path))
    else:
        raise ValueError(f"Unsupported document type: {suffix}")

    relative_source = path.relative_to(data_dir).as_posix()
    return Document(
        page_content=content,
        metadata={
            "source": relative_source,
            "title": path.stem,
            "document_type": suffix.lstrip("."),
            "date": "",
            "section": "",
            "doc_id": hashlib.sha256(relative_source.encode("utf-8")).hexdigest(),
            "doc_version": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        },
    )


def load_documents(
    data_dir: Path,
    *,
    deduplicate_content: bool = False,
) -> List[Document]:
    supported_extensions = {".txt", ".pdf", ".docx"}
    documents = []
    seen_versions = set()
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported_extensions:
            document = _read_document(path, data_dir)
            if deduplicate_content:
                version = document.metadata["doc_version"]
                if version in seen_versions:
                    continue
                seen_versions.add(version)
            documents.append(document)
    return documents


def _vector_id(doc_id: str, doc_version: str, chunk_index: int, content: str) -> str:
    identity = f"{doc_id}:{doc_version}:{chunk_index}:{content}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _make_vectors(chunks: Iterable[Document], embeddings: Any) -> List[dict]:
    documents = list(chunks)
    contents = [doc.page_content for doc in documents]
    # Batch embedding (M7): one embed_documents call for the whole corpus
    # instead of one embed_query per chunk. Fakes/providers without the
    # batch method fall back to per-chunk queries.
    embed_documents = getattr(embeddings, "embed_documents", None)
    if callable(embed_documents):
        values = embed_documents(contents)
    else:
        values = [embeddings.embed_query(content) for content in contents]
    if len(values) != len(documents):
        raise ConfigurationError(
            f"Embedding model returned {len(values)} vectors for {len(documents)} chunks."
        )

    vectors = []
    chunk_indexes: dict[str, int] = {}
    for doc, embedding_values in zip(documents, values):
        metadata = doc.metadata
        content = doc.page_content
        document_key = f"{metadata['doc_id']}:{metadata['doc_version']}"
        chunk_index = chunk_indexes.get(document_key, 0)
        chunk_indexes[document_key] = chunk_index + 1
        vectors.append(
            {
                "id": _vector_id(
                    metadata["doc_id"],
                    metadata["doc_version"],
                    chunk_index,
                    content,
                ),
                "values": embedding_values,
                "metadata": {
                    "source": metadata["source"],
                    "title": metadata["title"],
                    "document_type": metadata["document_type"],
                    "date": metadata["date"],
                    "section": metadata["section"],
                    "parent_id": str(metadata.get("parent_id", "")),
                    "retrieval_profile": str(metadata.get("retrieval_profile", "")),
                    "profile_version": metadata.get("profile_version", ""),
                    "chunking_strategy": str(metadata.get("chunking_strategy", "")),
                    "doc_id": metadata["doc_id"],
                    "doc_version": metadata["doc_version"],
                    "chunk_index": chunk_index,
                    "content": content,
                },
            }
        )
    return vectors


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


def ingest(tenant_slug: Optional[str] = None) -> int:
    settings = load_settings()
    if settings.vector_store_backend == "pinecone" and not settings.pinecone_api_key:
        raise ConfigurationError("PINECONE_API_KEY must be configured.")

    data_dir = settings.data_dir.resolve()
    if not data_dir.is_dir():
        raise ConfigurationError(f"DATA_DIR is not an existing directory: {data_dir}")

    namespace, profile, namespace_store = _resolve_ingest_context(settings, tenant_slug)
    documents = load_documents(
        data_dir, deduplicate_content=settings.ingest_deduplicate_identical_content
    )
    if not documents:
        raise ConfigurationError(f"No supported documents found in DATA_DIR: {data_dir}")

    chunks = build_chunker(profile).split_documents(documents)
    embeddings = build_embedding_provider(profile)
    dimension = embeddings.dimension()
    vectors = _make_vectors(chunks, embeddings)
    if not vectors:
        raise ConfigurationError(f"No searchable text was extracted from DATA_DIR: {data_dir}")

    vector_store = build_vector_store(settings)
    vector_store.ensure_index(dimension, ready_timeout_seconds=settings.index_ready_timeout_seconds)

    staging_namespace = f"{namespace}-staging-{uuid.uuid4().hex}"
    if len(staging_namespace) > 512:
        raise ConfigurationError("PINECONE_NAMESPACE is too long to create a staging namespace.")
    for start in range(0, len(vectors), 100):
        vector_store.upsert(vectors[start : start + 100], staging_namespace)
    promote_staged_namespace(
        vector_store,
        namespace_store,
        staging_namespace,
        len(vectors),
        settings.ingest_validation_timeout_seconds,
    )
    return len(vectors)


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
