from typing import List, Protocol, runtime_checkable

from ..config import ConfigurationError
from ..retrieval.embeddings import LazyHuggingFaceEmbeddings


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Port every embedding adapter implements."""

    def embed_query(self, text: str) -> List[float]: ...

    def embed_documents(self, texts: List[str]) -> List[List[float]]: ...

    def dimension(self) -> int: ...


class HuggingFaceEmbeddingProvider:
    """EmbeddingProvider backed by a lazily loaded sentence-transformer."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._lazy = LazyHuggingFaceEmbeddings(model_name=model_name)

    @property
    def is_loaded(self) -> bool:
        return self._lazy.is_loaded

    def embed_query(self, text: str) -> List[float]:
        return self._lazy.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._lazy.embed_documents(texts)

    def dimension(self) -> int:
        # langchain-huggingface stores the SentenceTransformer on `_client`;
        # keep `client` as a fallback for versions that expose it publicly.
        # Sentence Transformers 6 renamed the dimension accessor.
        for attribute in ("_client", "client"):
            client = getattr(self._lazy, attribute, None)
            for method_name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
                get_dimension = getattr(client, method_name, None)
                if callable(get_dimension):
                    dimension = get_dimension()
                    if (
                        isinstance(dimension, int)
                        and not isinstance(dimension, bool)
                        and dimension > 0
                    ):
                        return dimension
        probe = self.embed_query("embedding dimension probe")
        if not probe:
            raise ConfigurationError("The embedding model returned an empty vector.")
        return len(probe)
