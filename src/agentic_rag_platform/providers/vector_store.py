import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from pinecone import Pinecone, ServerlessSpec

from ..config import ConfigurationError

logger = logging.getLogger(__name__)


@runtime_checkable
class VectorStore(Protocol):
    """Port every vector-store adapter implements (Pinecone, pgvector, …)."""

    def ensure_index(self, dimension: int, ready_timeout_seconds: float = 60.0) -> None:
        """Create the index if missing, validate dimension, wait until ready."""
        ...

    def upsert(self, vectors: Sequence[Mapping[str, Any]], namespace: str) -> None: ...

    def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int,
        namespace: str,
        filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return normalized matches: {id, score, metadata}."""
        ...

    def namespace_vector_count(self, namespace: str) -> Optional[int]: ...

    def wait_for_namespace_count(
        self, namespace: str, expected_count: int, timeout_seconds: float
    ) -> None: ...

    def ping(self) -> bool: ...


@runtime_checkable
class NamespaceAdminStore(Protocol):
    """Optional capability: list and delete whole namespaces (pruning)."""

    def list_namespaces(self) -> List[str]: ...

    def delete_namespace(self, namespace: str) -> None: ...


@runtime_checkable
class KeywordSearchStore(Protocol):
    """Optional capability: keyword (lexical) retrieval beside dense search.

    Stores that cannot do keyword search (e.g. Pinecone) simply do not
    implement this; RetrievalService falls back to dense-only for hybrid
    profiles against such stores. The pgvector adapter implements it
    with Postgres full-text search (Milestone 3 PR-C).
    """

    def keyword_query(
        self,
        text: str,
        *,
        top_k: int,
        namespace: str,
        filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return normalized matches: {id, score, metadata}."""
        ...


class PineconeVectorStore:
    """VectorStore adapter backed by a Pinecone index."""

    def __init__(
        self,
        *,
        index_name: str,
        region: str = "us-east-1",
        api_key: Optional[str] = None,
        client: Any = None,
    ) -> None:
        self._index_name = index_name
        self._region = region
        self._client = client if client is not None else Pinecone(api_key=api_key)
        self._index = self._client.Index(index_name)

    @property
    def index_name(self) -> str:
        return self._index_name

    # -- index lifecycle --------------------------------------------------
    def index_dimension(self) -> Optional[int]:
        description = self._client.describe_index(self._index_name)
        dimension = (
            description.get("dimension")
            if isinstance(description, Mapping)
            else getattr(description, "dimension", None)
        )
        if isinstance(dimension, int) and not isinstance(dimension, bool) and dimension > 0:
            return dimension
        return None

    def ensure_dimension(self, expected_dimension: int) -> None:
        existing = self.index_dimension()
        if existing is not None and existing != expected_dimension:
            raise ConfigurationError(
                f"Index {self._index_name!r} uses dimension {existing}, but the configured "
                f"embedding model produces {expected_dimension} dimensions."
            )

    def wait_ready(self, timeout_seconds: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_seconds
        while True:
            description = self._client.describe_index(self._index_name)
            status = (
                description.get("status")
                if isinstance(description, Mapping)
                else getattr(description, "status", None)
            )
            ready = (
                status.get("ready")
                if isinstance(status, Mapping)
                else getattr(status, "ready", None)
            )
            if ready is True:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Pinecone index {self._index_name!r} did not become ready "
                    f"within {timeout_seconds:.0f} seconds."
                )
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    def ensure_index(self, dimension: int, ready_timeout_seconds: float = 60.0) -> None:
        if self._index_name not in self._client.list_indexes().names():
            self._client.create_index(
                name=self._index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=self._region),
            )
        else:
            self.ensure_dimension(dimension)
        self.wait_ready(ready_timeout_seconds)

    # -- data operations ----------------------------------------------------
    def upsert(self, vectors: Sequence[Mapping[str, Any]], namespace: str) -> None:
        self._index.upsert(vectors=list(vectors), namespace=namespace)

    def query(
        self,
        vector: Sequence[float],
        *,
        top_k: int,
        namespace: str,
        filter: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        options: Dict[str, Any] = {
            "vector": list(vector),
            "top_k": top_k,
            "include_metadata": True,
            "namespace": namespace,
        }
        if filter:
            options["filter"] = dict(filter)
        response = self._index.query(**options)
        raw_matches = (
            response.get("matches", [])
            if isinstance(response, Mapping)
            else getattr(response, "matches", [])
        )
        normalized = []
        for match in raw_matches or []:
            if isinstance(match, Mapping):
                metadata = match.get("metadata") or {}
                normalized.append(
                    {
                        "id": str(match.get("id", "")),
                        "score": float(match.get("score") or 0.0),
                        "metadata": dict(metadata),
                    }
                )
            else:
                normalized.append(
                    {
                        "id": str(getattr(match, "id", "")),
                        "score": float(getattr(match, "score", 0.0) or 0.0),
                        "metadata": dict(getattr(match, "metadata", {}) or {}),
                    }
                )
        return normalized

    def namespace_vector_count(self, namespace: str) -> Optional[int]:
        stats = self._index.describe_index_stats()
        namespaces = (
            stats.get("namespaces")
            if isinstance(stats, Mapping)
            else getattr(stats, "namespaces", None)
        )
        if not isinstance(namespaces, Mapping):
            raise ConfigurationError("Pinecone returned invalid index namespace statistics.")
        namespace_stats = namespaces.get(namespace)
        if namespace_stats is None:
            return None
        vector_count = (
            namespace_stats.get("vector_count")
            if isinstance(namespace_stats, Mapping)
            else getattr(namespace_stats, "vector_count", None)
        )
        if not isinstance(vector_count, int) or isinstance(vector_count, bool):
            raise ConfigurationError("Pinecone returned an invalid namespace vector count.")
        return vector_count

    def wait_for_namespace_count(
        self, namespace: str, expected_count: int, timeout_seconds: float
    ) -> None:
        deadline = time.monotonic() + timeout_seconds
        while True:
            if self.namespace_vector_count(namespace) == expected_count:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Staging namespace validation timed out "
                    f"(expected {expected_count} vectors, found {self.namespace_vector_count(namespace)})."
                )
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    def ping(self) -> bool:
        try:
            self._index.describe_index_stats()
            return True
        except Exception as error:  # noqa: BLE001 - readiness probe
            logger.warning("Vector store readiness check failed (%s).", type(error).__name__)
            return False

    def list_namespaces(self) -> List[str]:
        return [str(name) for name in (self._index.list_namespaces() or [])]

    def delete_namespace(self, namespace: str) -> None:
        self._index.delete_namespace(namespace)


def build_vector_store(settings: Any) -> Any:
    """Build the configured VectorStore adapter (Pinecone or pgvector)."""
    backend = (getattr(settings, "vector_store_backend", "pinecone") or "pinecone").lower()
    if backend == "pgvector":
        dsn = getattr(settings, "postgres_dsn", None)
        if not dsn:
            raise ConfigurationError("POSTGRES_DSN must be configured for VECTOR_STORE=pgvector.")
        from .pgvector_store import PgVectorStore

        return PgVectorStore(dsn)
    if backend != "pinecone":
        raise ConfigurationError("vector_store_backend must be 'pinecone' or 'pgvector'.")
    return PineconeVectorStore(
        index_name=settings.index_name,
        region=settings.pinecone_region,
        api_key=settings.pinecone_api_key,
    )
