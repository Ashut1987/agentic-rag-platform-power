"""Provider ports and adapters.

Ports define the seams the platform depends on; adapters implement them
for concrete services. Swapping a vector store, embedding model, or LLM
endpoint is a configuration change behind these interfaces.
"""

from .embeddings import EmbeddingProvider, HuggingFaceEmbeddingProvider
from .llm import LLMProvider, build_openai_compatible_model
from .vector_store import PineconeVectorStore, VectorStore

__all__ = [
    "EmbeddingProvider",
    "HuggingFaceEmbeddingProvider",
    "LLMProvider",
    "PineconeVectorStore",
    "VectorStore",
    "build_openai_compatible_model",
]
