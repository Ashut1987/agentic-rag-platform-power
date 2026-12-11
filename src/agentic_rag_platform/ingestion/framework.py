"""Ingestion framework (Milestone 9 #4).

The monolithic ingest path decomposed into staged workers —
load -> chunk -> embed -> upsert -> activate — registered in code
and composed by `ingestion.service.ingest`. Logic is moved verbatim
from the service (document loading, vector construction incl. stable
ids and profile stamping); staged-namespace atomicity, tenant
routing, and manifest semantics are unchanged. `service.py`
re-exports `load_documents`/`_make_vectors` for compatibility.
"""

import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import docx2txt
import pypdf
from langchain_core.documents import Document
from pydantic import BaseModel

from ..config import ConfigurationError
from ..domain.workers import WorkerKind, WorkerRegistry, WorkerSpec


class LoadedDocument(BaseModel):
    source: str
    title: str
    document_type: str
    date: str = ""
    section: str = ""
    doc_id: str
    doc_version: str
    content: str
    parent_id: str = ""
    retrieval_profile: str = ""
    profile_version: str = ""
    chunking_strategy: str = ""


class LoadDocumentsInput(BaseModel):
    data_dir: str
    deduplicate_content: bool = False


class LoadDocumentsOutput(BaseModel):
    documents: List[LoadedDocument]


class ChunkDocumentsInput(BaseModel):
    documents: List[LoadedDocument]


class ChunkDocumentsOutput(BaseModel):
    chunks: List[LoadedDocument]


class EmbedChunksInput(BaseModel):
    chunks: List[LoadedDocument]


class EmbedChunksOutput(BaseModel):
    vectors: List[Dict[str, Any]]


class UpsertChunksInput(BaseModel):
    vectors: List[Dict[str, Any]]
    staging_namespace: str


class UpsertChunksOutput(BaseModel):
    count: int
    staging_namespace: str


class ActivateCorpusInput(BaseModel):
    staging_namespace: str
    expected_count: int
    timeout_seconds: float = 60.0


class ActivateCorpusOutput(BaseModel):
    activated_namespace: str
    count: int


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


def _to_model(document: Document) -> LoadedDocument:
    metadata = document.metadata
    return LoadedDocument(
        source=metadata["source"],
        title=metadata["title"],
        document_type=metadata["document_type"],
        date=metadata.get("date", ""),
        section=metadata.get("section", ""),
        doc_id=metadata["doc_id"],
        doc_version=metadata["doc_version"],
        content=document.page_content,
        parent_id=str(metadata.get("parent_id", "")),
        retrieval_profile=str(metadata.get("retrieval_profile", "")),
        profile_version=str(metadata.get("profile_version", "")),
        chunking_strategy=str(metadata.get("chunking_strategy", "")),
    )


def _to_document(model: LoadedDocument) -> Document:
    return Document(
        page_content=model.content,
        metadata={
            "source": model.source,
            "title": model.title,
            "document_type": model.document_type,
            "date": model.date,
            "section": model.section,
            "doc_id": model.doc_id,
            "doc_version": model.doc_version,
            "parent_id": model.parent_id,
            "retrieval_profile": model.retrieval_profile,
            "profile_version": model.profile_version,
            "chunking_strategy": model.chunking_strategy,
        },
    )


def _load_handler(payload: LoadDocumentsInput) -> LoadDocumentsOutput:
    documents = load_documents(
        Path(payload.data_dir), deduplicate_content=payload.deduplicate_content
    )
    return LoadDocumentsOutput(documents=[_to_model(doc) for doc in documents])


def _make_chunk_handler(chunker: Any):
    def handler(payload: ChunkDocumentsInput) -> ChunkDocumentsOutput:
        documents = [_to_document(model) for model in payload.documents]
        chunks = chunker.split_documents(documents)
        return ChunkDocumentsOutput(chunks=[_to_model(doc) for doc in chunks])

    return handler


def _make_embed_handler(embeddings: Any):
    def handler(payload: EmbedChunksInput) -> EmbedChunksOutput:
        documents = [_to_document(model) for model in payload.chunks]
        return EmbedChunksOutput(vectors=_make_vectors(documents, embeddings))

    return handler


def _make_upsert_handler(vector_store: Any, embeddings: Any, *, index_ready_timeout_seconds: float):
    def handler(payload: UpsertChunksInput) -> UpsertChunksOutput:
        vector_store.ensure_index(
            embeddings.dimension(),
            ready_timeout_seconds=index_ready_timeout_seconds,
        )
        for start in range(0, len(payload.vectors), 100):
            vector_store.upsert(payload.vectors[start : start + 100], payload.staging_namespace)
        return UpsertChunksOutput(
            count=len(payload.vectors), staging_namespace=payload.staging_namespace
        )

    return handler


def _make_activate_handler(
    vector_store: Any,
    namespace_store: Any,
    promote_fn: Optional[Callable[..., None]] = None,
):
    def handler(payload: ActivateCorpusInput) -> ActivateCorpusOutput:
        if promote_fn is not None:
            promote_fn(
                vector_store,
                namespace_store,
                payload.staging_namespace,
                payload.expected_count,
                payload.timeout_seconds,
            )
        else:
            vector_store.wait_for_namespace_count(
                payload.staging_namespace,
                payload.expected_count,
                payload.timeout_seconds,
            )
            namespace_store.promote(payload.staging_namespace)
        return ActivateCorpusOutput(
            activated_namespace=payload.staging_namespace, count=payload.expected_count
        )

    return handler


def register_ingestion_workers(
    *,
    chunker: Any,
    embeddings: Any,
    vector_store: Any,
    namespace_store: Any,
    index_ready_timeout_seconds: float = 60.0,
    promote_fn: Optional[Callable[..., None]] = None,
    registry: Optional[WorkerRegistry] = None,
) -> WorkerRegistry:
    """Register the five staged ingestion workers (load/chunk/embed/upsert/activate)."""
    registry = registry or WorkerRegistry()
    registry.register(
        WorkerSpec(
            name="load_documents",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=LoadDocumentsInput,
            output_schema=LoadDocumentsOutput,
            handler=_load_handler,
            timeout_s=300.0,
        )
    )
    registry.register(
        WorkerSpec(
            name="chunk_documents",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=ChunkDocumentsInput,
            output_schema=ChunkDocumentsOutput,
            handler=_make_chunk_handler(chunker),
            timeout_s=300.0,
        )
    )
    registry.register(
        WorkerSpec(
            name="embed_chunks",
            version="1.0.0",
            kind=WorkerKind.MODEL,
            input_schema=EmbedChunksInput,
            output_schema=EmbedChunksOutput,
            handler=_make_embed_handler(embeddings),
            timeout_s=3600.0,
        )
    )
    registry.register(
        WorkerSpec(
            name="upsert_chunks",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=UpsertChunksInput,
            output_schema=UpsertChunksOutput,
            handler=_make_upsert_handler(
                vector_store,
                embeddings,
                index_ready_timeout_seconds=index_ready_timeout_seconds,
            ),
            timeout_s=3600.0,
        )
    )
    registry.register(
        WorkerSpec(
            name="activate_corpus",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=ActivateCorpusInput,
            output_schema=ActivateCorpusOutput,
            handler=_make_activate_handler(vector_store, namespace_store, promote_fn),
            timeout_s=3600.0,
        )
    )
    return registry
