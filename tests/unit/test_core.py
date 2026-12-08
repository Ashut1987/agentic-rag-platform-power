import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from pydantic import ValidationError

from agentic_rag_platform.api import QueryRequest
from agentic_rag_platform.ingestion.service import (
    ConfigurationError,
    _embedding_dimension,
    _ensure_index_dimension,
    _index_dimension,
    _make_vectors,
    _vector_id,
    _wait_for_index_ready,
    load_documents,
)
from agentic_rag_platform.retrieval.embeddings import LazyHuggingFaceEmbeddings
from agentic_rag_platform.retrieval.graph import (
    ProductionAgentGraph,
    parse_critic_verdict,
)


class CriticVerdictTests(unittest.TestCase):
    def test_accepts_complete_structured_verdict(self):
        verdict = {
            "groundedness": True,
            "relevance": True,
            "insufficient_evidence": False,
            "unsupported_claims": [],
        }

        self.assertEqual(parse_critic_verdict(json.dumps(verdict)), verdict)

    def test_rejects_malformed_or_incomplete_verdict(self):
        verdict = parse_critic_verdict('{"groundedness": true}')

        self.assertFalse(verdict["groundedness"])
        self.assertTrue(verdict["insufficient_evidence"])

    def test_accepts_fenced_verdict_with_empty_evidence_array(self):
        verdict = parse_critic_verdict(
            """```json
            {
              "groundedness": true,
              "relevance": true,
              "insufficient_evidence": [],
              "unsupported_claims": []
            }
            ```"""
        )

        self.assertEqual(
            verdict,
            {
                "groundedness": True,
                "relevance": True,
                "insufficient_evidence": False,
                "unsupported_claims": [],
            },
        )

    def test_graph_routes_valid_retry_and_exhausted_verdicts(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.max_rewrites = 1
        valid = {
            "critic_verdict": {
                "groundedness": True,
                "relevance": True,
                "insufficient_evidence": False,
                "unsupported_claims": [],
            },
            "loop_count": 0,
        }
        failed = {
            "critic_verdict": {
                "groundedness": False,
                "relevance": True,
                "insufficient_evidence": False,
                "unsupported_claims": ["unsupported date"],
            },
            "loop_count": 0,
        }

        self.assertEqual(graph.route_after_critic(valid), "valid")
        self.assertEqual(graph.route_after_critic(failed), "retry")
        self.assertEqual(graph.route_after_critic({**failed, "loop_count": 1}), "invalid")


class TimeoutBudgetTests(unittest.TestCase):
    def test_worst_case_covers_initial_and_rewrite_cycles(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.llm_timeout_seconds = 60
        graph.critic_timeout_seconds = 15
        graph.max_rewrites = 1

        self.assertEqual(graph.worst_case_llm_seconds(), 210.0)

    def test_worst_case_without_rewrites(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.llm_timeout_seconds = 60
        graph.critic_timeout_seconds = 15
        graph.max_rewrites = 0

        self.assertEqual(graph.worst_case_llm_seconds(), 75.0)


class StableIngestionIdTests(unittest.TestCase):
    def test_chunk_ids_are_stable_and_content_sensitive(self):
        first = _vector_id("document-id", "version", 0, "chunk text")
        repeated = _vector_id("document-id", "version", 0, "chunk text")
        changed = _vector_id("document-id", "version", 0, "updated chunk")

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, changed)

    def test_identical_sources_are_retained_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            (data_dir / "first.txt").write_text("same document", encoding="utf-8")
            (data_dir / "copy.txt").write_text("same document", encoding="utf-8")

            documents = load_documents(data_dir)

        self.assertEqual(len(documents), 2)

    def test_identical_source_documents_can_be_deduplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            (data_dir / "first.txt").write_text("same document", encoding="utf-8")
            (data_dir / "copy.txt").write_text("same document", encoding="utf-8")

            documents = load_documents(data_dir, deduplicate_content=True)

        self.assertEqual(len(documents), 1)

    def test_chunk_indexes_are_document_relative(self):
        class FakeEmbeddings:
            def __init__(self):
                self.batches = []

            def embed_documents(self, texts):
                self.batches.append(list(texts))
                return [[0.0] * 3 for _ in texts]

            def embed_query(self, _text):  # pragma: no cover - must not be used
                raise AssertionError("batched embed_documents must be used")

        def chunk(doc_id, content):
            return Document(
                page_content=content,
                metadata={
                    "source": f"{doc_id}.txt",
                    "title": doc_id,
                    "document_type": "txt",
                    "date": "",
                    "section": "",
                    "doc_id": doc_id,
                    "doc_version": "v1",
                },
            )

        fake = FakeEmbeddings()
        vectors = _make_vectors(
            [
                chunk("first", "first chunk"),
                chunk("first", "second chunk"),
                chunk("second", "first chunk"),
            ],
            fake,
        )

        self.assertEqual([vector["metadata"]["chunk_index"] for vector in vectors], [0, 1, 0])
        self.assertEqual(fake.batches, [["first chunk", "second chunk", "first chunk"]])


class IngestionIndexTests(unittest.TestCase):
    def test_embedding_dimension_uses_the_sentence_transformer_client(self):
        embeddings = SimpleNamespace(_client=SimpleNamespace(get_embedding_dimension=lambda: 768))

        self.assertEqual(_embedding_dimension(embeddings), 768)

    def test_embedding_dimension_supports_the_legacy_accessor(self):
        embeddings = SimpleNamespace(
            client=SimpleNamespace(get_sentence_embedding_dimension=lambda: 1024)
        )

        self.assertEqual(_embedding_dimension(embeddings), 1024)

    def test_embedding_dimension_falls_back_to_a_probe(self):
        class FakeEmbeddings:
            client = None

            def embed_query(self, _text):
                return [0.0] * 384

        self.assertEqual(_embedding_dimension(FakeEmbeddings()), 384)

    def test_index_dimension_reads_object_and_mapping_shapes(self):
        object_pinecone = SimpleNamespace(
            describe_index=lambda _name: SimpleNamespace(dimension=384)
        )
        mapping_pinecone = SimpleNamespace(describe_index=lambda _name: {"dimension": 384})

        self.assertEqual(_index_dimension(object_pinecone, "index"), 384)
        self.assertEqual(_index_dimension(mapping_pinecone, "index"), 384)

    def test_index_dimension_mismatch_fails_explicitly(self):
        with self.assertRaises(ConfigurationError):
            _ensure_index_dimension("index", 768, 384)

    def test_index_readiness_waits_for_ready_status(self):
        ready_description = SimpleNamespace(status=SimpleNamespace(ready=True))
        pinecone = SimpleNamespace(describe_index=lambda _name: ready_description)

        _wait_for_index_ready(pinecone, "index", 0)

    def test_index_readiness_fails_explicitly_when_not_ready(self):
        pending_description = SimpleNamespace(status=SimpleNamespace(ready=False))
        pinecone = SimpleNamespace(describe_index=lambda _name: pending_description)

        with self.assertRaises(TimeoutError):
            _wait_for_index_ready(pinecone, "index", 0)


class LazyEmbeddingsTests(unittest.TestCase):
    def test_model_loads_once_on_first_use_not_at_construction(self):
        constructed = []

        class FakeDelegate:
            def embed_query(self, text):
                return [float(len(text))]

        def fake_factory(**kwargs):
            constructed.append(kwargs)
            return FakeDelegate()

        with patch(
            "agentic_rag_platform.retrieval.embeddings.HuggingFaceEmbeddings",
            side_effect=fake_factory,
        ):
            embeddings = LazyHuggingFaceEmbeddings(model_name="fake-model")
            self.assertEqual(constructed, [])
            self.assertFalse(embeddings.is_loaded)

            self.assertEqual(embeddings.embed_query("abcd"), [4.0])
            self.assertEqual(len(constructed), 1)
            self.assertTrue(embeddings.is_loaded)

            embeddings.embed_query("xy")
            self.assertEqual(len(constructed), 1)


class RerankTests(unittest.IsolatedAsyncioTestCase):
    async def test_rerank_uses_the_rewritten_query(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        state = {
            "query": "original apple question",
            "sub_queries": ["rewritten zebra query"],
            "retrieved_documents": [
                {"content": "apple orchard fruit", "score": 0.0},
                {"content": "zebra stripes animal", "score": 0.0},
            ],
        }

        result = await graph.rerank_node(state)

        self.assertEqual(result["reranked_documents"][0]["content"], "zebra stripes animal")


class ReadinessTests(unittest.IsolatedAsyncioTestCase):
    class FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, _url):
            return SimpleNamespace(is_success=True)

    @staticmethod
    def graph_with_namespaces(namespaces):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.namespace = "portfolio-documents"
        graph.local_model_base_url = "http://127.0.0.1:11435/v1"
        graph.active_namespace_store = SimpleNamespace(read=lambda _namespace: "active-ns")
        graph.index = SimpleNamespace(describe_index_stats=lambda: {"namespaces": namespaces})
        graph.embeddings = SimpleNamespace(is_loaded=False)
        return graph

    async def test_readiness_requires_the_active_corpus(self):
        graph = self.graph_with_namespaces({"active-ns": {"vector_count": 3}})

        with patch("httpx.AsyncClient", self.FakeHttpClient):
            readiness = await graph.check_dependencies()

        self.assertEqual(
            readiness,
            {"pinecone": True, "local_model": True, "active_corpus": True, "embeddings": True},
        )

    async def test_readiness_fails_when_the_active_corpus_is_empty(self):
        graph = self.graph_with_namespaces({"active-ns": {"vector_count": 0}})

        with patch("httpx.AsyncClient", self.FakeHttpClient):
            readiness = await graph.check_dependencies()

        self.assertFalse(readiness["active_corpus"])


class QueryValidationTests(unittest.TestCase):
    def test_strips_query_and_rejects_blank_or_oversized_input(self):
        self.assertEqual(QueryRequest(query="  portfolio question  ").query, "portfolio question")

        with self.assertRaises(ValidationError):
            QueryRequest(query="   ")
        with self.assertRaises(ValidationError):
            QueryRequest(query="q" * 4001)
        with self.assertRaises(ValidationError):
            QueryRequest(query="valid question", unexpected="field")


if __name__ == "__main__":
    unittest.main()
