"""Provider ports and adapters.

Ports define the seams the platform depends on; adapters implement them
for concrete services. Swapping a vector store, embedding model, or LLM
endpoint is a configuration change behind these interfaces.
"""

from .embeddings import EmbeddingProvider, HuggingFaceEmbeddingProvider
from .llm import LLMProvider, build_openai_compatible_model
from .pgvector_store import PgVectorStore
from .reranking import (
    CrossEncoderReranker,
    LexicalReranker,
    OnnxCrossEncoderReranker,
    RerankerProvider,
    build_reranker,
)
from .vector_store import (
    KeywordSearchStore,
    NamespaceAdminStore,
    PineconeVectorStore,
    VectorStore,
    build_vector_store,
)

__all__ = [
    "CrossEncoderReranker",
    "EmbeddingProvider",
    "HuggingFaceEmbeddingProvider",
    "KeywordSearchStore",
    "LLMProvider",
    "OnnxCrossEncoderReranker",
    "NamespaceAdminStore",
    "LexicalReranker",
    "PgVectorStore",
    "PineconeVectorStore",
    "RerankerProvider",
    "VectorStore",
    "build_openai_compatible_model",
    "build_reranker",
    "build_vector_store",
]
