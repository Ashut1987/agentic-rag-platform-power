"""Offline retrieval evaluation runner (Milestone 3 PR-D, Stage F).

Runs a golden question set through RetrievalService (embedding + vector
store + rerank only — no LLM generation, so sweeps stay fast and cheap)
and reports document-level Recall@k, candidate recall, MRR, nDCG@k,
hit rate, and latency percentiles. This is the evidence gate for
profile tuning: a profile change is promoted only when these numbers
improve on the golden set.

CLI:
    agentic-rag-evaluate [--profile NAME] [--golden-file PATH]
                         [--output PATH] [--limit N]
                         [--fail-under-recall THRESHOLD]
"""

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from dotenv import load_dotenv

from ..config import load_settings
from ..providers.embeddings import build_embedding_provider
from ..providers.vector_store import build_vector_store
from ..retrieval.service import RetrievalService
from ..retrieval_profiles import select_profile
from ..storage.active_namespace import ActiveNamespaceStore
from .models import GoldenQuestion, GoldenSet

load_dotenv()


def _is_relevant(source: str, expected: set) -> bool:
    return source in expected


def recall_at_k(sources_in_rank_order: Sequence[str], expected: set, k: int) -> float:
    if not expected:
        return 0.0
    found = {source for source in sources_in_rank_order[:k] if source in expected}
    return len(found) / len(expected)


def reciprocal_rank(sources_in_rank_order: Sequence[str], expected: set) -> float:
    for index, source in enumerate(sources_in_rank_order):
        if source in expected:
            return 1.0 / (index + 1)
    return 0.0


def ndcg_at_k(sources_in_rank_order: Sequence[str], expected: set, k: int) -> float:
    # Document-level relevance: only the first chunk from each expected
    # document earns gain, so duplicate chunks cannot inflate DCG past
    # the ideal (which is also document-based).
    seen: set = set()
    dcg = 0.0
    for index, source in enumerate(sources_in_rank_order[:k]):
        if source in expected and source not in seen:
            dcg += 1.0 / math.log2(index + 2)
            seen.add(source)
    ideal_relevant = min(k, len(expected))
    idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_relevant))
    return dcg / idcg if idcg else 0.0


def _percentile(values: List[float], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (percent / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    fraction = rank - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


@dataclass
class EvaluationRunner:
    service: RetrievalService
    k: Optional[int] = None

    @property
    def final_k(self) -> int:
        if self.k is not None:
            return self.k
        return self.service.final_k

    async def evaluate(self, questions: Sequence[GoldenQuestion]) -> Dict[str, Any]:
        per_question: List[Dict[str, Any]] = []
        for question in questions:
            expected = set(question.expected_sources)
            started = time.perf_counter()
            candidates = await self.service.retrieve([question.question])
            final = await self.service.rerank(question.question, candidates)
            latency_ms = (time.perf_counter() - started) * 1000.0

            candidate_sources = [str(chunk["source"]) for chunk in candidates]
            final_sources = [str(chunk["source"]) for chunk in final]
            per_question.append(
                {
                    "id": question.id,
                    "recall_at_k": recall_at_k(final_sources, expected, self.final_k),
                    "candidate_recall": recall_at_k(
                        candidate_sources, expected, len(candidate_sources)
                    ),
                    "mrr": reciprocal_rank(final_sources, expected),
                    "ndcg_at_k": ndcg_at_k(final_sources, expected, self.final_k),
                    "hit": reciprocal_rank(final_sources, expected) > 0,
                    "latency_ms": round(latency_ms, 2),
                    "final_sources": final_sources,
                }
            )

        latencies = [row["latency_ms"] for row in per_question]
        metrics = {
            "recall_at_k": statistics.fmean(row["recall_at_k"] for row in per_question),
            "candidate_recall": statistics.fmean(row["candidate_recall"] for row in per_question),
            "mrr": statistics.fmean(row["mrr"] for row in per_question),
            "ndcg_at_k": statistics.fmean(row["ndcg_at_k"] for row in per_question),
            "hit_rate": statistics.fmean(1.0 if row["hit"] else 0.0 for row in per_question),
        }
        profile = self.service.profile
        return {
            "profile_id": profile.profile_id if profile else None,
            "k": self.final_k,
            "question_count": len(per_question),
            "metrics": {name: round(value, 4) for name, value in metrics.items()},
            "latency_ms": {
                "mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
                "p50": round(_percentile(latencies, 50), 2),
                "p95": round(_percentile(latencies, 95), 2),
            },
            "questions": per_question,
        }


def _build_runner(profile_name: Optional[str]) -> EvaluationRunner:
    settings = load_settings()
    if profile_name:
        from dataclasses import replace

        settings = replace(settings, retrieval_profile=profile_name)
    profile = select_profile(settings)
    service = RetrievalService(
        vector_store=build_vector_store(settings),
        embeddings=build_embedding_provider(profile),
        active_namespace_store=ActiveNamespaceStore(settings.active_namespace_file),
        namespace=settings.pinecone_namespace,
        profile=profile,
    )
    return EvaluationRunner(service=service)


def recall_below_threshold(report: dict, threshold: float) -> bool:
    """True when measured Recall@k is strictly below the gate threshold."""
    return float(report["metrics"]["recall_at_k"]) < threshold


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality on a golden set.")
    parser.add_argument("--golden-file", default="tests/fixtures/golden-set.json")
    parser.add_argument(
        "--profile", default=None, help="Retrieval profile name (default: settings)"
    )
    parser.add_argument("--output", default=None, help="Write the JSON report to this path")
    parser.add_argument(
        "--limit", type=int, default=None, help="Only evaluate the first N questions"
    )
    parser.add_argument(
        "--fail-under-recall",
        type=float,
        default=None,
        metavar="THRESHOLD",
        help="Exit 1 when Recall@k is below THRESHOLD (0..1); for CI/nightly gates",
    )
    args = parser.parse_args()
    if args.fail_under_recall is not None and not 0.0 <= args.fail_under_recall <= 1.0:
        parser.error("--fail-under-recall must be between 0 and 1")

    golden = GoldenSet.model_validate(
        json.loads(Path(args.golden_file).read_text(encoding="utf-8"))
    )
    questions = golden.questions[: args.limit] if args.limit else golden.questions
    report = asyncio.run(_build_runner(args.profile).evaluate(questions))

    print(
        json.dumps(
            {
                key: report[key]
                for key in ("profile_id", "k", "question_count", "metrics", "latency_ms")
            },
            indent=2,
        )
    )
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote report to {args.output}")
    if args.fail_under_recall is not None and recall_below_threshold(
        report, args.fail_under_recall
    ):
        print(
            f"Recall@k {report['metrics']['recall_at_k']} is below "
            f"--fail-under-recall {args.fail_under_recall}.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
