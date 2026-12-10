"""RerankerProvider port + adapters (Milestone 3 PR-C).

Rerankers rescore already-retrieved chunks against the active query and
return them ordered by descending score. Final-k selection and the
context-token budget stay in RetrievalService so every strategy shares
the same truncation behaviour. The cross-encoder model loads lazily on
first use (mirroring the embedding provider), and its factory is
injectable for tests.
"""

import logging
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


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


class OnnxCrossEncoderReranker:
    """Cross-encoder backed by an ONNX export via onnxruntime (no torch).

    Encodes (query, chunk) pairs with the model's tokenizer, runs the
    ONNX graph, and maps logits through a sigmoid — matching the
    sentence-transformers CrossEncoder default activation for single-label
    rerankers. Session/tokenizer load lazily; factories are injectable.
    """

    def __init__(
        self,
        model_name: str,
        *,
        revision: str | None = None,
        max_input_tokens: int = 512,
        session_factory: Optional[Callable[..., Any]] = None,
        tokenizer_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.max_input_tokens = max_input_tokens
        self._session_factory = session_factory
        self._tokenizer_factory = tokenizer_factory
        self._session: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()

    def _load(self) -> tuple[Any, Any]:
        if self._session is None:
            with self._lock:
                if self._session is None:
                    if self._tokenizer_factory is not None:
                        self._tokenizer = self._tokenizer_factory(
                            self.model_name, revision=self.revision
                        )
                    else:
                        from tokenizers import Tokenizer

                        self._tokenizer = Tokenizer.from_pretrained(
                            self.model_name, revision=self.revision or "main"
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
                            repo_id=self.model_name,
                            filename="onnx/model.onnx",
                            revision=self.revision,
                        )
                        try:
                            hf_hub_download(
                                repo_id=self.model_name,
                                filename="onnx/model.onnx_data",
                                revision=self.revision,
                            )
                        except Exception:  # noqa: BLE001 - optional external data
                            logger.debug("No ONNX external data file for %s.", self.model_name)
                        self._session = ort.InferenceSession(
                            model_path, providers=["CPUExecutionProvider"]
                        )
        return self._session, self._tokenizer

    @staticmethod
    def _sigmoid(values: Any) -> List[float]:
        import numpy as np

        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        out = np.where(arr >= 0, 1.0 / (1.0 + np.exp(-np.clip(arr, -500, 500))), 0.0)
        negative = arr < 0
        exp_x = np.exp(np.clip(arr[negative], -500, 500))
        out[negative] = exp_x / (1.0 + exp_x)
        return out.tolist()

    def rerank(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not chunks:
            return []
        session, tokenizer = self._load()
        import numpy as np

        encodings = [tokenizer.encode(query, str(chunk["content"])) for chunk in chunks]
        pad_id = tokenizer.token_to_id("[PAD]") or 0
        max_len = max(len(enc.ids) for enc in encodings)
        input_ids = np.full((len(chunks), max_len), pad_id, dtype=np.int64)
        attention = np.zeros((len(chunks), max_len), dtype=np.int64)
        token_types = np.zeros((len(chunks), max_len), dtype=np.int64)
        for row, enc in enumerate(encodings):
            length = len(enc.ids)
            input_ids[row, :length] = enc.ids
            attention[row, :length] = list(enc.attention_mask)[:length] or [1] * length
            type_ids = list(getattr(enc, "type_ids", [0] * length))
            token_types[row, :length] = type_ids[:length]
        feed: Dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention}
        input_names = {item.name for item in session.get_inputs()}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = token_types
        logits = session.run(None, feed)[0]
        scores = self._sigmoid(logits)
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

        spec = RERANKER_CATALOG[reranking.model]
        if spec.backend == "onnx":
            return OnnxCrossEncoderReranker(
                reranking.model,
                revision=spec.revision,
                max_input_tokens=spec.max_input_tokens,
            )
        return CrossEncoderReranker(reranking.model, revision=spec.revision)
    return LexicalReranker()
