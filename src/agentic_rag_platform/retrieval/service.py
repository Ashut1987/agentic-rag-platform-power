"""RetrievalService: profile-driven retrieval + reranking (Milestone 3 PR-B/C).

Extracted from the LangGraph nodes in ``graph.py`` so retrieval can be
exercised offline (evaluation sweeps, PR-D) without the agent cycle.
Dense candidate retrieval (optional score threshold) is followed by the
profile's reranker (none / lexical / cross-encoder via
``providers.reranking``), bounded by final_k and the profile's context
token budget. Hybrid profiles additionally fuse a keyword leg with
reciprocal-rank fusion when the store implements the optional
``KeywordSearchStore`` capability (pgvector, PR-C); dense-only stores
fall back to dense results.

Profile agreement: vectors are stamped with the retrieval profile that
produced them at ingestion time. A stamped chunk whose profile differs
from this service's profile fails explicitly instead of silently mixing
embedding spaces. Unstamped chunks (pre-profile corpora) are allowed but
unverifiable.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict

from ..config import ConfigurationError
from ..domain.profiles import RetrievalProfile
from ..providers.reranking import RerankerProvider, build_reranker

logger = logging.getLogger(__name__)

_RRF_K = 60


class RetrievedChunk(TypedDict):
    id: str
    doc_id: str
    doc_version: str
    content: str
    source: str
    title: str
    document_type: str
    date: str
    section: str
    chunk_index: int
    score: float
    parent_id: str
    chunking_strategy: str


@dataclass
class RetrievalService:
    vector_store: Any
    embeddings: Any
    active_namespace_store: Any
    namespace: str
    profile: Optional[RetrievalProfile] = None
    reranker: Optional[RerankerProvider] = None

    def __post_init__(self) -> None:
        if self.reranker is None and self.profile is not None:
            self.reranker = build_reranker(self.profile)

    @property
    def candidate_k(self) -> int:
        return self.profile.retrieval.candidate_k if self.profile else 8

    @property
    def final_k(self) -> int:
        return self.profile.retrieval.final_k if self.profile else 5

    def _validate_stamped_profile(self, metadata: Dict[str, Any]) -> None:
        if self.profile is None:
            return
        stamped = str(metadata.get("retrieval_profile", "") or "")
        if stamped and stamped != self.profile.profile_id:
            raise ConfigurationError(
                f"Active corpus was ingested with retrieval profile {stamped!r} but "
                f"this service is configured for {self.profile.profile_id!r}. "
                "Re-ingest the corpus with the configured profile "
                "(agentic-rag-ingest) or select the matching RETRIEVAL_PROFILE."
            )

    def _normalize_match(self, match: Dict[str, Any]) -> Optional[RetrievedChunk]:
        metadata = match.get("metadata") or {}
        self._validate_stamped_profile(metadata)
        content = metadata.get("content")
        if not content:
            return None
        return {
            "id": str(match.get("id", "")),
            "doc_id": str(metadata.get("doc_id", "")),
            "doc_version": str(metadata.get("doc_version", "")),
            "content": str(content),
            "source": str(metadata.get("source", "unknown")),
            "title": str(metadata.get("title", metadata.get("source", "unknown"))),
            "document_type": str(metadata.get("document_type", "")),
            "date": str(metadata.get("date", "")),
            "section": str(metadata.get("section", "")),
            "chunk_index": int(metadata.get("chunk_index", 0)),
            "score": float(match.get("score") or 0.0),
            "parent_id": str(metadata.get("parent_id", "")),
            "chunking_strategy": str(metadata.get("chunking_strategy", "")),
        }

    @staticmethod
    def _metadata_filter(
        document_type: Optional[str], source: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        metadata_filter: Dict[str, Any] = {}
        if document_type:
            metadata_filter["document_type"] = {"$eq": document_type}
        if source:
            metadata_filter["source"] = {"$eq": source}
        return metadata_filter or None

    @staticmethod
    def _dedupe(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        by_id: Dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            previous = by_id.get(chunk["id"])
            if previous is None or chunk["score"] > previous["score"]:
                by_id[chunk["id"]] = chunk
        return sorted(by_id.values(), key=lambda chunk: chunk["score"], reverse=True)

    async def retrieve(
        self,
        sub_queries: List[str],
        *,
        document_type: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        active_namespace = self.active_namespace_store.read(self.namespace)
        metadata_filter = self._metadata_filter(document_type, source)
        dense_chunks = await self._dense_retrieve(
            sub_queries, active_namespace=active_namespace, metadata_filter=metadata_filter
        )
        if self.profile is None or self.profile.retrieval.mode != "hybrid":
            return dense_chunks
        keyword_chunks = await self._keyword_retrieve(
            sub_queries, active_namespace=active_namespace, metadata_filter=metadata_filter
        )
        if not keyword_chunks:
            return dense_chunks
        return self._fuse_rrf(dense_chunks, keyword_chunks)

    async def _dense_retrieve(
        self,
        sub_queries: List[str],
        *,
        active_namespace: str,
        metadata_filter: Optional[Dict[str, Any]],
    ) -> List[RetrievedChunk]:
        score_threshold = self.profile.retrieval.score_threshold if self.profile else None
        collected: List[RetrievedChunk] = []
        for sub_query in sub_queries:
            query_vector = await asyncio.to_thread(self.embeddings.embed_query, sub_query)
            matches = await asyncio.to_thread(
                self.vector_store.query,
                query_vector,
                top_k=self.candidate_k,
                namespace=active_namespace,
                filter=metadata_filter,
            )
            for match in matches:
                if (
                    score_threshold is not None
                    and float(match.get("score") or 0.0) < score_threshold
                ):
                    continue
                chunk = self._normalize_match(match)
                if chunk is not None:
                    collected.append(chunk)
        return self._dedupe(collected)

    async def _keyword_retrieve(
        self,
        sub_queries: List[str],
        *,
        active_namespace: str,
        metadata_filter: Optional[Dict[str, Any]],
    ) -> List[RetrievedChunk]:
        keyword_query = getattr(self.vector_store, "keyword_query", None)
        if not callable(keyword_query):
            logger.warning(
                "Hybrid profile requested but vector store %s has no keyword leg; "
                "falling back to dense-only retrieval.",
                type(self.vector_store).__name__,
            )
            return []
        collected: List[RetrievedChunk] = []
        for sub_query in sub_queries:
            matches = await asyncio.to_thread(
                keyword_query,
                sub_query,
                top_k=self.candidate_k,
                namespace=active_namespace,
                filter=metadata_filter,
            )
            for match in matches:
                chunk = self._normalize_match(match)
                if chunk is not None:
                    collected.append(chunk)
        return self._dedupe(collected)

    @staticmethod
    def _fuse_rrf(
        dense_chunks: List[RetrievedChunk], keyword_chunks: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        fused: Dict[str, RetrievedChunk] = {}
        scores: Dict[str, float] = {}
        for ranking in (dense_chunks, keyword_chunks):
            for rank, chunk in enumerate(ranking):
                chunk_id = chunk["id"]
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
                fused.setdefault(chunk_id, chunk)
        combined = [{**chunk, "score": scores[chunk["id"]]} for chunk in fused.values()]
        combined.sort(key=lambda chunk: chunk["score"], reverse=True)
        return combined

    async def rerank(self, active_query: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        ranked_chunks = list(chunks)
        candidate_n = self.profile.reranking.candidate_n if self.profile else None
        if candidate_n is not None:
            ranked_chunks = ranked_chunks[:candidate_n]
        reranker = self.reranker
        if reranker is None and self.profile is None:
            from ..providers.reranking import LexicalReranker

            reranker = LexicalReranker()
        if reranker is not None:
            # Reranking follows the (possibly rewritten) query that produced
            # these candidates, not necessarily the original user query.
            ranked_chunks = await asyncio.to_thread(reranker.rerank, active_query, ranked_chunks)
        ranked_chunks.sort(key=lambda chunk: chunk["score"], reverse=True)
        if self.profile is not None and self.profile.chunking.strategy == "structure-aware":
            ranked_chunks = self._expand_parents(ranked_chunks)

        selected: List[RetrievedChunk] = []
        context_tokens = 0
        max_context_tokens = self.profile.max_context_tokens if self.profile else None
        for chunk in ranked_chunks:
            if len(selected) >= self.final_k:
                break
            estimate = max(1, (len(chunk["content"]) + 3) // 4)
            if (
                max_context_tokens is not None
                and selected
                and context_tokens + estimate > max_context_tokens
            ):
                continue
            selected.append(chunk)
            context_tokens += estimate
        return selected

    @staticmethod
    def _expand_parents(ranked: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Replace sibling chunks of a section parent with one merged chunk.

        Only candidates already retrieved participate (candidate-pool
        expansion): the winning chunk per parent keeps its identity/score
        and gains the deduped content of its sibling candidates in rank
        order. The caller's final-k/context-budget selection then bounds
        the expanded content. Chunks without a section-level parent
        (missing parent_id, or parent is the whole document) pass through.
        """
        groups: Dict[str, List[RetrievedChunk]] = {}
        for chunk in ranked:
            parent_id = str(chunk.get("parent_id", "") or "")
            if parent_id and parent_id != str(chunk.get("doc_id", "")):
                groups.setdefault(parent_id, []).append(chunk)

        expanded: List[RetrievedChunk] = []
        seen_parents: set = set()
        for chunk in ranked:
            parent_id = str(chunk.get("parent_id", "") or "")
            if not parent_id or parent_id == str(chunk.get("doc_id", "")):
                expanded.append(chunk)
                continue
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            siblings = groups[parent_id]
            if len(siblings) == 1:
                expanded.append(chunk)
                continue
            contents: List[str] = []
            seen_contents: set = set()
            for sibling in siblings:
                if sibling["content"] not in seen_contents:
                    seen_contents.add(sibling["content"])
                    contents.append(str(sibling["content"]))
            expanded.append({**chunk, "content": "\n\n".join(contents)})
        return expanded

    async def search(
        self,
        sub_queries: List[str],
        *,
        query_for_rerank: str,
        document_type: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        candidates = await self.retrieve(sub_queries, document_type=document_type, source=source)
        return await self.rerank(query_for_rerank, candidates)
