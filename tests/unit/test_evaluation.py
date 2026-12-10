import hashlib
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from agentic_rag_platform.domain.profiles import bootstrap_general_profile
from agentic_rag_platform.evaluation.models import GoldenQuestion, GoldenSet
from agentic_rag_platform.evaluation.runner import (
    EvaluationRunner,
    ndcg_at_k,
    recall_at_k,
    recall_below_threshold,
    reciprocal_rank,
)
from agentic_rag_platform.evaluation.runner import (
    main as evaluation_main,
)
from agentic_rag_platform.retrieval.service import RetrievalService

_DIM = 64


def _vectorize(text):
    vector = [0.0] * _DIM
    for word in text.lower().split():
        digest = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vector[digest % _DIM] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class FakeEmbeddings:
    def embed_query(self, text):
        return _vectorize(text)

    def embed_documents(self, texts):
        return [_vectorize(text) for text in texts]


class FakeVectorStore:
    """In-memory cosine store over (source, content) chunks."""

    def __init__(self, chunks):
        self.chunks = chunks

    def query(self, vector, *, top_k, namespace, filter=None):
        scored = []
        for chunk in self.chunks:
            doc_vector = _vectorize(chunk["content"])
            score = sum(a * b for a, b in zip(vector, doc_vector, strict=True))
            scored.append(
                {
                    "id": chunk["id"],
                    "score": score,
                    "metadata": {
                        "content": chunk["content"],
                        "source": chunk["source"],
                        "title": chunk["source"],
                        "doc_id": chunk["id"],
                        "doc_version": "v1",
                        "chunk_index": 0,
                        "retrieval_profile": "bootstrap-general@v1",
                    },
                }
            )
        scored.sort(key=lambda match: match["score"], reverse=True)
        return scored[:top_k]


def _runner():
    store = FakeVectorStore(
        [
            {
                "id": "leave",
                "source": "sample-corpus/employee-handbook.txt",
                "content": "annual leave entitlement carry forward payroll reimbursement",
            },
            {
                "id": "security",
                "source": "sample-corpus/it-security-policy.txt",
                "content": "phishing incident reporting response password mfa",
            },
            {
                "id": "release",
                "source": "sample-corpus/product-release-notes.txt",
                "content": "product release export timeout workaround version",
            },
        ]
    )
    service = RetrievalService(
        vector_store=store,
        embeddings=FakeEmbeddings(),
        active_namespace_store=SimpleNamespace(read=lambda _ns: "active-ns"),
        namespace="portfolio-documents",
        profile=bootstrap_general_profile(),
    )
    return EvaluationRunner(service=service)


class MetricFunctionTests(unittest.TestCase):
    def test_recall_and_mrr(self):
        ranked = ["b.txt", "a.txt", "c.txt"]

        self.assertEqual(recall_at_k(ranked, {"a.txt"}, 1), 0.0)
        self.assertEqual(recall_at_k(ranked, {"a.txt"}, 2), 1.0)
        self.assertEqual(recall_at_k(ranked, {"a.txt", "c.txt"}, 3), 1.0)
        self.assertAlmostEqual(reciprocal_rank(ranked, {"a.txt"}), 0.5)
        self.assertEqual(reciprocal_rank(ranked, {"missing.txt"}), 0.0)

    def test_ndcg_perfect_and_zero_rankings(self):
        self.assertAlmostEqual(ndcg_at_k(["a.txt", "b.txt"], {"a.txt", "b.txt"}, 2), 1.0)
        self.assertEqual(ndcg_at_k(["x.txt", "y.txt"], {"a.txt"}, 2), 0.0)
        self.assertAlmostEqual(ndcg_at_k(["b.txt", "a.txt"], {"a.txt"}, 2), 1 / math.log2(3))
        # Duplicate chunks from one expected doc count once (nDCG <= 1).
        self.assertLessEqual(ndcg_at_k(["a.txt", "a.txt", "b.txt"], {"a.txt", "b.txt"}, 3), 1.0)


class EvaluationRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_evaluate_reports_recall_mrr_and_latency(self):
        runner = _runner()
        questions = [
            GoldenQuestion(
                id="leave",
                question="annual leave carry forward",
                expected_sources=["sample-corpus/employee-handbook.txt"],
            ),
            GoldenQuestion(
                id="phishing",
                question="phishing incident reporting",
                expected_sources=["sample-corpus/it-security-policy.txt"],
            ),
            GoldenQuestion(
                id="unknown-topic",
                question="quantum chromodynamics lattice gauge theory",
                expected_sources=["sample-corpus/employee-handbook.txt"],
            ),
        ]

        report = await runner.evaluate(questions)

        self.assertEqual(report["profile_id"], "bootstrap-general@v1")
        self.assertEqual(report["question_count"], 3)
        by_id = {row["id"]: row for row in report["questions"]}
        self.assertGreater(by_id["leave"]["recall_at_k"], 0.0)
        self.assertGreater(by_id["phishing"]["mrr"], 0.0)
        self.assertIn("latency_ms", by_id["leave"])
        self.assertGreaterEqual(report["metrics"]["hit_rate"], 0.66)
        self.assertGreater(report["latency_ms"]["p95"], 0.0)

    def test_golden_set_fixture_validates(self):
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "fixtures" / "golden-set.json"
        golden = GoldenSet.model_validate(json.loads(path.read_text(encoding="utf-8")))

        self.assertGreaterEqual(len(golden.questions), 30)
        self.assertTrue(all(q.expected_sources for q in golden.questions))
        ids = [q.id for q in golden.questions]
        self.assertEqual(len(ids), len(set(ids)))

    def test_seed_golden_sets_meet_minimums(self):
        import json
        from pathlib import Path

        seed_dir = Path(__file__).resolve().parents[1] / "fixtures" / "golden"
        seed_files = sorted(seed_dir.glob("*.json"))
        self.assertGreaterEqual(len(seed_files), 3)
        for path in seed_files:
            golden = GoldenSet.model_validate(json.loads(path.read_text(encoding="utf-8")))
            self.assertGreaterEqual(len(golden.questions), 10, path.name)
            ids = [q.id for q in golden.questions]
            self.assertEqual(len(ids), len(set(ids)), path.name)
            self.assertTrue(all(q.expected_sources for q in golden.questions), path.name)

    def test_fail_under_recall_gate(self):
        report = {"metrics": {"recall_at_k": 0.4}}
        self.assertTrue(recall_below_threshold(report, 0.5))
        self.assertFalse(recall_below_threshold(report, 0.4))

        class FakeRunner:
            async def evaluate(self, _questions):
                return {
                    "profile_id": "bootstrap-general",
                    "k": 5,
                    "question_count": 1,
                    "metrics": {"recall_at_k": 0.4},
                    "latency_ms": {"mean": 1.0, "p50": 1.0, "p95": 1.0},
                    "questions": [],
                }

        with (
            patch(
                "agentic_rag_platform.evaluation.runner._build_runner",
                return_value=FakeRunner(),
            ),
            patch(
                "sys.argv",
                ["agentic-rag-evaluate", "--limit", "1", "--fail-under-recall", "0.5"],
            ),
        ):
            with self.assertRaises(SystemExit) as caught:
                evaluation_main()
            self.assertEqual(caught.exception.code, 1)

        with (
            patch(
                "agentic_rag_platform.evaluation.runner._build_runner",
                return_value=FakeRunner(),
            ),
            patch(
                "sys.argv",
                ["agentic-rag-evaluate", "--limit", "1", "--fail-under-recall", "0.3"],
            ),
        ):
            evaluation_main()  # passes the gate: no SystemExit


if __name__ == "__main__":
    unittest.main()
