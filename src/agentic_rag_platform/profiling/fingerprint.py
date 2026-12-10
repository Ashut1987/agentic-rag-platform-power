"""Deterministic corpus fingerprinting (no LLM, no model downloads).

Signals are intentionally simple text statistics over the extracted
documents: length distribution, heading/clause/table/code line ratios,
duplicate rate, paragraph sizes, and Unicode script mix (a cheap
language hint — Devanagari share implies Hindi/mixed-language queries).
"""

import re
import statistics
from pathlib import Path
from typing import Dict, Iterable, List

from langchain_core.documents import Document

from ..ingestion.chunkers import approximate_token_count
from ..ingestion.service import load_documents
from .models import CorpusFingerprint

_HEADING_PATTERN = re.compile(
    r"^(?:#{1,6}\s+\S.*"
    r"|\d+(?:\.\d+)*\.?\s+\S.*"
    r"|(?:chapter|section|article|regulation|clause|part|schedule)\b.*)$",
    re.IGNORECASE,
)
_CLAUSE_PATTERN = re.compile(r"^\d+(?:\.\d+)*\.?\s+\S")
_CODE_PATTERN = re.compile(r"^\s*(def |class |function\s|import |from \S+ import|#include)")

_SCRIPT_RANGES = {
    "latin": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)),
    "devanagari": ((0x0900, 0x097F),),
    "arabic": ((0x0600, 0x06FF),),
    "cjk": ((0x4E00, 0x9FFF), (0x3040, 0x30FF)),
    "cyrillic": ((0x0400, 0x04FF),),
}
_LANGUAGE_BY_SCRIPT = {
    "latin": "en",
    "devanagari": "hi",
    "arabic": "ar",
    "cjk": "zh",
    "cyrillic": "ru",
}


def _script_shares(text: str) -> Dict[str, float]:
    counts = {name: 0 for name in _SCRIPT_RANGES}
    other = 0
    total = 0
    for char in text:
        if not char.isalpha():
            continue
        total += 1
        codepoint = ord(char)
        for name, ranges in _SCRIPT_RANGES.items():
            if any(low <= codepoint <= high for low, high in ranges):
                counts[name] += 1
                break
        else:
            other += 1
    if total == 0:
        return {}
    shares = {name: count / total for name, count in counts.items() if count}
    if other:
        shares["other"] = other / total
    return shares


def profile_documents(documents: Iterable[Document]) -> CorpusFingerprint:
    docs = list(documents)
    texts = [doc.page_content for doc in docs]
    total_chars = sum(len(text) for text in texts)
    doc_tokens = [approximate_token_count(text) for text in texts]
    total_tokens = sum(doc_tokens)

    nonempty_lines = 0
    heading_lines = 0
    clause_lines = 0
    table_lines = 0
    code_lines = 0
    paragraph_tokens: List[float] = []
    for text in texts:
        for paragraph in re.split(r"\n\s*\n", text):
            if paragraph.strip():
                paragraph_tokens.append(approximate_token_count(paragraph))
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            nonempty_lines += 1
            if len(line) <= 120 and _HEADING_PATTERN.match(line):
                heading_lines += 1
            if _CLAUSE_PATTERN.match(line):
                clause_lines += 1
            if "|" in line or line.count("\t") >= 2:
                table_lines += 1
            if _CODE_PATTERN.match(line):
                code_lines += 1

    versions = [str(doc.metadata.get("doc_version", "")) for doc in docs]
    unique_versions = len({v for v in versions if v})
    duplicate_rate = 1.0 - (unique_versions / len(docs)) if docs and unique_versions else 0.0

    shares = _script_shares("\n".join(texts))
    dominant_script = max(shares, key=shares.get) if shares else "other"
    dominant_language = _LANGUAGE_BY_SCRIPT.get(dominant_script, "other")

    return CorpusFingerprint(
        document_count=len(docs),
        total_chars=total_chars,
        approx_total_tokens=total_tokens,
        avg_doc_tokens=statistics.fmean(doc_tokens) if doc_tokens else 0.0,
        p95_doc_tokens=_percentile(doc_tokens, 95),
        heading_ratio=(heading_lines / nonempty_lines) if nonempty_lines else 0.0,
        clause_density_per_1k_tokens=(
            (clause_lines / total_tokens) * 1000.0 if total_tokens else 0.0
        ),
        table_line_ratio=(table_lines / nonempty_lines) if nonempty_lines else 0.0,
        code_line_ratio=(code_lines / nonempty_lines) if nonempty_lines else 0.0,
        duplicate_rate=duplicate_rate,
        avg_paragraph_tokens=(statistics.fmean(paragraph_tokens) if paragraph_tokens else 0.0),
        script_shares={name: round(value, 4) for name, value in shares.items()},
        dominant_language_hint=dominant_language,
    )


def _percentile(values: List[int], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (percent / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def profile_data_dir(data_dir: Path) -> CorpusFingerprint:
    return profile_documents(load_documents(data_dir))
