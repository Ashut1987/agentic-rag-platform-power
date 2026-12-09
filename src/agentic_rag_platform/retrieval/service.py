"""RetrievalService: profile-driven retrieval + reranking (Milestone 3 PR-B).

Extracted from the LangGraph nodes in ``graph.py`` so retrieval can be
exercised offline (evaluation sweeps, PR-D) without the agent cycle, and
so PR-C can add hybrid fusion / cross-encoder reranking behind the same
seams. Behaviour is identical to the former node implementations:
dense candidate retrieval with dedupe, optional score threshold, then
lexical (or no) reranking bounded by final_k and the profile's context
token budget.

Profile agreement: vectors are stamped with the retrieval profile that
produced them at ingestion time. A stamped chunk whose profile differs
from this service's profile fails explicitly instead of silently mixing
embedding spaces. Unstamped chunks (pre-profile corpora) are allowed but
unverifiable.
"""

import asyncio
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict

from ..config import ConfigurationError
from ..domain.profiles import RetrievalProfile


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


@dataclass
class RetrievalService:
    vector_store: Any
    embeddings: Any
    active_namespace_store: Any
    namespace: str
    profile: Optional[RetrievalProfile] = None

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

    async def retrieve(
        self,
        sub_queries: List[str],
        *,
        document_type: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        chunks_by_id: Dict[str, RetrievedChunk] = {}
        active_namespace = self.active_namespace_store.read(self.namespace)
        score_threshold = self.profile.retrieval.score_threshold if self.profile else None
        for sub_query in sub_queries:
            query_vector = await asyncio.to_thread(self.embeddings.embed_query, sub_query)
            metadata_filter: Dict[str, Any] = {}
            if document_type:
                metadata_filter["document_type"] = {"$eq": document_type}
            if source:
                metadata_filter["source"] = {"$eq": source}
            matches = await asyncio.to_thread(
                self.vector_store.query,
                query_vector,
                top_k=self.candidate_k,
                namespace=active_namespace,
                filter=metadata_filter or None,
            )
            for match in matches:
                if (
                    score_threshold is not None
                    and float(match.get("score") or 0.0) < score_threshold
                ):
                    continue
                metadata = match.get("metadata") or {}
                self._validate_stamped_profile(metadata)
                content = metadata.get("content")
                if not content:
                    continue
                chunk_id = str(match.get("id", ""))
                chunk: RetrievedChunk = {
                    "id": chunk_id,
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
                }
                previous = chunks_by_id.get(chunk_id)
                if previous is None or chunk["score"] > previous["score"]:
                    chunks_by_id[chunk_id] = chunk
        return sorted(chunks_by_id.values(), key=lambda chunk: chunk["score"], reverse=True)

    async def rerank(self, active_query: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        ranked_chunks = list(chunks)
        if self.profile is None or self.profile.reranking.strategy == "lexical":
            # Lexical reranking follows the (possibly rewritten) query that
            # produced these candidates, not necessarily the original query.
            query_terms = set(re.findall(r"\w+", active_query.lower()))
            rescored = []
            for chunk in ranked_chunks:
                content_terms = set(re.findall(r"\w+", chunk["content"].lower()))
                lexical_overlap = len(query_terms & content_terms) / max(len(query_terms), 1)
                rescored.append({**chunk, "score": chunk["score"] + 0.25 * lexical_overlap})
            ranked_chunks = rescored
        ranked_chunks.sort(key=lambda chunk: chunk["score"], reverse=True)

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
