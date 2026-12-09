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
    """EmbeddingProvider backed by a lazily loaded sentence-transformer.

    Asymmetric models (e.g. multilingual-e5) require different query and
    passage prefixes; those come from the retrieval profile's catalog spec
    and are applied here so callers stay model-agnostic.
    """

    def __init__(
        self,
        model_name: str,
        *,
        query_prefix: str = "",
        passage_prefix: str = "",
        normalize: bool = False,
        revision: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.normalize = normalize
        self.revision = revision
        kwargs: dict = {}
        if normalize:
            kwargs["encode_kwargs"] = {"normalize_embeddings": True}
        if revision:
            kwargs["model_kwargs"] = {"revision": revision}
        self._lazy = LazyHuggingFaceEmbeddings(model_name=model_name, **kwargs)

    @property
    def is_loaded(self) -> bool:
        return self._lazy.is_loaded

    def embed_query(self, text: str) -> List[float]:
        return self._lazy.embed_query(f"{getattr(self, 'query_prefix', '')}{text}")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        prefix = getattr(self, "passage_prefix", "")
        return self._lazy.embed_documents([f"{prefix}{text}" for text in texts])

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


def build_embedding_provider(profile: object) -> HuggingFaceEmbeddingProvider:
    """Build the lazy HF provider for a profile's catalogued embedding spec."""
    embedding = profile.embedding  # type: ignore[attr-defined]
    spec = embedding.catalog
    return HuggingFaceEmbeddingProvider(
        embedding.model,
        query_prefix=spec.query_prefix,
        passage_prefix=spec.passage_prefix,
        normalize=spec.normalize,
        revision=spec.revision,
    )
