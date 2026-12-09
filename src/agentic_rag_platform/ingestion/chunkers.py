"""Chunker port + strategies (Milestone 3, PR-A).

Strategies are selected by the retrieval profile, never hard-coded in the
ingestion service. Token-sized profiles use an approximate token length
function (the model-specific tokenizer is not loaded during chunking in
PR-A); the profile validation hard cap against the embedding model's
limit remains the correctness gate.
"""

import math
import re
from typing import Iterable, List, Protocol, runtime_checkable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..domain.profiles import RetrievalProfile


def approximate_token_count(text: str) -> int:
    if not text.strip():
        return 0
    return max(1, math.ceil(len(text) / 4))


@runtime_checkable
class Chunker(Protocol):
    """Port every chunking strategy implements."""

    def split_documents(self, documents: Iterable[Document]) -> List[Document]: ...


_HEADING_PATTERN = re.compile(
    r"^(?:#{1,6}\s+\S.*"
    r"|\d+(?:\.\d+)*\.?\s+\S.*"
    r"|(?:chapter|section|article|regulation|clause|part|schedule)\b.*)$",
    re.IGNORECASE,
)


class _ProfileChunker:
    def __init__(self, profile: RetrievalProfile) -> None:
        self.profile = profile
        spec = profile.chunking
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=spec.chunk_size,
            chunk_overlap=spec.overlap,
            length_function=len if spec.size_unit == "chars" else approximate_token_count,
        )

    def _stamp(
        self,
        document: Document,
        content: str,
        *,
        parent_id: str,
        section: str | None = None,
    ) -> Document:
        metadata = dict(document.metadata)
        metadata.update(
            {
                "parent_id": parent_id,
                "retrieval_profile": self.profile.profile_id,
                "profile_version": self.profile.version,
                "chunking_strategy": self.profile.chunking.strategy,
            }
        )
        if section is not None:
            metadata["section"] = section
        return Document(page_content=content, metadata=metadata)

    def _split_text(self, text: str) -> List[str]:
        return [piece for piece in self._splitter.split_text(text) if piece.strip()]


class RecursiveChunker(_ProfileChunker):
    """Boundary-respecting recursive split at the profile's size/overlap."""

    def split_documents(self, documents: Iterable[Document]) -> List[Document]:
        chunks: List[Document] = []
        for document in documents:
            parent_id = str(document.metadata.get("doc_id", ""))
            for piece in self._split_text(document.page_content):
                chunks.append(self._stamp(document, piece, parent_id=parent_id))
        return chunks


class StructureAwareChunker(_ProfileChunker):
    """Split on heading/clause boundaries first, then recursively if needed.

    PR-A works on extracted text heuristics (headings, numbered clauses,
    chapter/section markers); preserving true document hierarchy from the
    parsers is a later parser upgrade. Each section becomes a parent unit
    whose id and heading are stamped on its chunks.
    """

    def split_documents(self, documents: Iterable[Document]) -> List[Document]:
        chunks: List[Document] = []
        for document in documents:
            doc_id = str(document.metadata.get("doc_id", ""))
            for index, (heading, segment) in enumerate(self._segments(document.page_content)):
                parent_id = f"{doc_id}:s{index}" if doc_id else f"section-{index}"
                for piece in self._split_text(segment):
                    chunks.append(
                        self._stamp(document, piece, parent_id=parent_id, section=heading)
                    )
        return chunks

    @staticmethod
    def _segments(text: str) -> List[tuple[str, str]]:
        segments: List[tuple[str, str]] = []
        heading = ""
        lines: List[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            is_heading = (
                bool(stripped) and len(stripped) <= 120 and _HEADING_PATTERN.match(stripped)
            )
            if is_heading and (lines or heading):
                segments.append((heading, "\n".join(lines).strip()))
                heading, lines = stripped, [line]
            else:
                if is_heading and not lines:
                    heading = stripped
                lines.append(line)
        if lines or heading:
            segments.append((heading, "\n".join(lines).strip()))
        return [(head, body) for head, body in segments if body]


def build_chunker(profile: RetrievalProfile) -> Chunker:
    if profile.chunking.strategy == "structure-aware":
        return StructureAwareChunker(profile)
    return RecursiveChunker(profile)
