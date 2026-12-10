import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np

from ..config import ConfigurationError
from ..retrieval.embeddings import LazyHuggingFaceEmbeddings

logger = logging.getLogger(__name__)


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


class OnnxEmbeddingProvider:
    """EmbeddingProvider backed by an ONNX export via onnxruntime (no torch).

    Tokenizes with the model's own tokenizer, runs the ONNX graph, and
    applies mean pooling (+ optional L2 normalization) matching the
    sentence-transformers pooling config. Session/tokenizer load lazily
    on first use; both factories are injectable for tests. Query/passage
    prefixes are applied exactly as in the HF provider.
    """

    def __init__(
        self,
        model_name: str,
        *,
        revision: Optional[str] = None,
        max_input_tokens: int = 512,
        query_prefix: str = "",
        passage_prefix: str = "",
        normalize: bool = False,
        session_factory: Optional[Callable[..., Any]] = None,
        tokenizer_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.max_input_tokens = max_input_tokens
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.normalize = normalize
        self._session_factory = session_factory
        self._tokenizer_factory = tokenizer_factory
        self._session: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()

    def _load(self) -> tuple[Any, Any]:
        if self._session is None:
            with self._lock:
                if self._session is None:
                    repo_id = (
                        self.model_name
                        if "/" in self.model_name
                        else f"sentence-transformers/{self.model_name}"
                    )
                    if self._tokenizer_factory is not None:
                        self._tokenizer = self._tokenizer_factory(
                            self.model_name, revision=self.revision
                        )
                    else:
                        from tokenizers import Tokenizer

                        self._tokenizer = Tokenizer.from_pretrained(
                            repo_id, revision=self.revision or "main"
                        )
                        self._tokenizer.enable_truncation(max_length=self.max_input_tokens)
                    if self._session_factory is not None:
                        self._session = self._session_factory(
                            self.model_name, revision=self.revision
                        )
                    else:
                        import onnxruntime as ort
                        from huggingface_hub import hf_hub_download

                        model_path = hf_hub_download(
                            repo_id=repo_id,
                            filename="onnx/model.onnx",
                            revision=self.revision,
                        )
                        try:
                            # Large exports (e.g. BGE-M3) reference external data.
                            hf_hub_download(
                                repo_id=repo_id,
                                filename="onnx/model.onnx_data",
                                revision=self.revision,
                            )
                        except Exception:  # noqa: BLE001 - optional external data file
                            logger.debug("No ONNX external data file for %s.", repo_id)
                        self._session = ort.InferenceSession(
                            model_path, providers=["CPUExecutionProvider"]
                        )
        return self._session, self._tokenizer

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def _embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        session, tokenizer = self._load()
        encodings = tokenizer.encode_batch(texts, add_special_tokens=True)
        pad_id = tokenizer.token_to_id("[PAD]") or 0
        max_len = max(len(enc.ids) for enc in encodings)
        input_ids = np.full((len(texts), max_len), pad_id, dtype=np.int64)
        attention = np.zeros((len(texts), max_len), dtype=np.int64)
        for row, enc in enumerate(encodings):
            length = len(enc.ids)
            input_ids[row, :length] = enc.ids
            attention[row, :length] = list(enc.attention_mask)[:length] or [1] * length
        feed: Dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention}
        input_names = {item.name for item in session.get_inputs()}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)
        hidden = np.asarray(session.run(None, feed)[0], dtype=np.float64)
        mask = attention[:, :, None].astype(np.float64)
        summed = (hidden * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), 1, None)
        embeddings = summed / counts
        if self.normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, 1e-12, None)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._embed([f"{self.query_prefix}{text}"])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed([f"{self.passage_prefix}{text}" for text in texts])

    def dimension(self) -> int:
        probe = self.embed_query("embedding dimension probe")
        if not probe:
            raise ConfigurationError("The embedding model returned an empty vector.")
        return len(probe)


def build_embedding_provider(profile: object):
    """Build the lazy provider for a profile's catalogued embedding spec."""
    embedding = profile.embedding  # type: ignore[attr-defined]
    spec = embedding.catalog
    if spec.backend == "onnx":
        return OnnxEmbeddingProvider(
            embedding.model,
            revision=spec.revision,
            max_input_tokens=spec.max_input_tokens,
            query_prefix=spec.query_prefix,
            passage_prefix=spec.passage_prefix,
            normalize=spec.normalize,
        )
    return HuggingFaceEmbeddingProvider(
        embedding.model,
        query_prefix=spec.query_prefix,
        passage_prefix=spec.passage_prefix,
        normalize=spec.normalize,
        revision=spec.revision,
    )
