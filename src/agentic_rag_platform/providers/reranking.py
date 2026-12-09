"""RerankerProvider port + adapters (Milestone 3 PR-C).

Rerankers rescore already-retrieved chunks against the active query and
return them ordered by descending score. Final-k selection and the
context-token budget stay in RetrievalService so every strategy shares
the same truncation behaviour. The cross-encoder model loads lazily on
first use (mirroring the embedding provider), and its factory is
injectable for tests.
"""

import re
import threading
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class RerankerProvider(Protocol):
    """Port every reranking adapter implements."""

    def rerank(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]: ...


class LexicalReranker:
    """Overlap-based baseline (the original graph node logic)."""

    def rerank(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        query_terms = set(re.findall(r"\w+", query.lower()))
        rescored = []
        for chunk in chunks:
            content_terms = set(re.findall(r"\w+", str(chunk["content"]).lower()))
            lexical_overlap = len(query_terms & content_terms) / max(len(query_terms), 1)
            rescored.append({**chunk, "score": float(chunk["score"]) + 0.25 * lexical_overlap})
        rescored.sort(key=lambda chunk: chunk["score"], reverse=True)
        return rescored


class CrossEncoderReranker:
    """Cross-encoder adapter (e.g. BGE reranker) via sentence-transformers."""

    def __init__(
        self,
        model_name: str,
        *,
        revision: str | None = None,
        model_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self._model_factory = model_factory
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    if self._model_factory is not None:
                        self._model = self._model_factory(self.model_name, revision=self.revision)
                    else:
                        from sentence_transformers import CrossEncoder

                        self._model = CrossEncoder(self.model_name, revision=self.revision)
        return self._model

    def rerank(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not chunks:
            return []
        pairs = [(query, str(chunk["content"])) for chunk in chunks]
        scores = self._load().predict(pairs)
        rescored = [
            {**chunk, "score": float(score)} for chunk, score in zip(chunks, scores, strict=True)
        ]
        rescored.sort(key=lambda chunk: chunk["score"], reverse=True)
        return rescored


def build_reranker(profile: Any) -> Optional[RerankerProvider]:
    """Build the reranker for a profile, or None for strategy=none."""
    reranking = profile.reranking
    if reranking.strategy == "none":
        return None
    if reranking.strategy == "cross-encoder":
        from ..domain.profiles import RERANKER_CATALOG

        return CrossEncoderReranker(
            reranking.model, revision=RERANKER_CATALOG[reranking.model].revision
        )
    return LexicalReranker()
