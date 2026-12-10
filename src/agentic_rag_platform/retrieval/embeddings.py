import logging
import threading
from typing import Any, List

logger = logging.getLogger(__name__)


class LazyHuggingFaceEmbeddings:
    """HuggingFaceEmbeddings constructed on first use, not at startup.

    API startup previously downloaded/loaded the embedding model during
    lifespan construction, which could exceed container health-check
    start periods on a cold cache. This wrapper defers construction
    until the first embed call (thread-safe) while exposing the same
    embed_query/embed_documents surface used by retrieval and ingestion.
    Attribute access for anything else (e.g. ``_client`` during
    dimension discovery) also triggers the one-time load.
    """

    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self._model_name = model_name
        self._kwargs = kwargs
        self._delegate: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._delegate is not None

    def _load(self) -> Any:
        # Imported lazily so ONNX-backed deployments (the shipped default)
        # never import langchain-huggingface/sentence-transformers/torch.
        from langchain_huggingface import HuggingFaceEmbeddings

        if self._delegate is None:
            with self._lock:
                if self._delegate is None:
                    logger.info("Loading embedding model %s on first use.", self._model_name)
                    self._delegate = HuggingFaceEmbeddings(
                        model_name=self._model_name, **self._kwargs
                    )
        return self._delegate

    def embed_query(self, text: str) -> List[float]:
        return self._load().embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._load().embed_documents(texts)

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes not found on this wrapper.
        return getattr(self._load(), name)
