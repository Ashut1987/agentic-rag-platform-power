import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from pydantic import ValidationError

from agentic_rag_platform.api import QueryRequest
from agentic_rag_platform.config import PlatformSettings, load_settings
from agentic_rag_platform.ingestion.service import (
    ConfigurationError,
    _make_vectors,
    _vector_id,
    load_documents,
)
from agentic_rag_platform.providers.embeddings import HuggingFaceEmbeddingProvider
from agentic_rag_platform.providers.vector_store import PineconeVectorStore
from agentic_rag_platform.retrieval.embeddings import LazyHuggingFaceEmbeddings
from agentic_rag_platform.retrieval.graph import (
    ProductionAgentGraph,
    bind_critic_llm,
    parse_critic_verdict,
    try_parse_critic_verdict,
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

    def test_try_parse_distinguishes_malformed_from_failure(self):
        self.assertIsNone(try_parse_critic_verdict("not json at all"))
        self.assertIsNone(try_parse_critic_verdict('{"groundedness": true}'))
        parsed = try_parse_critic_verdict(
            '{"groundedness": false, "relevance": true,'
            ' "insufficient_evidence": false, "unsupported_claims": ["x"]}'
        )
        self.assertIsNotNone(parsed)
        self.assertFalse(parsed["groundedness"])

    def test_malformed_critic_routes_valid_not_invalid(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.max_rewrites = 1
        malformed_state = {
            "critic_verdict": parse_critic_verdict("garbage"),
            "critic_malformed": True,
            "loop_count": 0,
        }
        self.assertEqual(graph.route_after_critic(malformed_state), "valid")

    def test_bind_critic_llm_falls_back_without_bind(self):
        class PlainLLM:
            pass

        plain = PlainLLM()
        self.assertIs(bind_critic_llm(plain), plain)

        class ExplodingBindLLM:
            def bind(self, **_kwargs):
                raise RuntimeError("unsupported")

        exploding = ExplodingBindLLM()
        self.assertIs(bind_critic_llm(exploding), exploding)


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
    @staticmethod
    def provider_with_lazy(lazy):
        provider = HuggingFaceEmbeddingProvider.__new__(HuggingFaceEmbeddingProvider)
        provider.model_name = "fake-model"
        provider._lazy = lazy
        return provider

    def test_embedding_dimension_uses_the_sentence_transformer_client(self):
        lazy = SimpleNamespace(
            _client=SimpleNamespace(get_embedding_dimension=lambda: 768),
            embed_query=lambda _text: [0.0] * 768,
        )

        self.assertEqual(self.provider_with_lazy(lazy).dimension(), 768)

    def test_embedding_dimension_supports_the_legacy_accessor(self):
        lazy = SimpleNamespace(
            _client=None,
            client=SimpleNamespace(get_sentence_embedding_dimension=lambda: 1024),
            embed_query=lambda _text: [0.0] * 1024,
        )

        self.assertEqual(self.provider_with_lazy(lazy).dimension(), 1024)

    def test_embedding_dimension_falls_back_to_a_probe(self):
        lazy = SimpleNamespace(
            _client=None,
            client=None,
            embed_query=lambda _text: [0.0] * 384,
        )

        self.assertEqual(self.provider_with_lazy(lazy).dimension(), 384)

    @staticmethod
    def fake_client(dimension=384, ready=True, names=("index",)):
        class FakeIndex:
            def describe_index_stats(self):
                return {"namespaces": {}}

        class FakePinecone:
            def __init__(self):
                self.names = list(names)
                self.created = None

            def list_indexes(self):
                return SimpleNamespace(names=lambda: list(self.names))

            def create_index(self, **kwargs):
                self.created = kwargs
                self.names.append(kwargs["name"])

            def describe_index(self, _name):
                return {"dimension": dimension, "status": {"ready": ready}}

            def Index(self, _name):
                return FakeIndex()

        return FakePinecone()

    def test_index_dimension_reads_mapping_shape(self):
        store = PineconeVectorStore(index_name="index", client=self.fake_client())

        self.assertEqual(store.index_dimension(), 384)

    def test_ensure_dimension_mismatch_fails_explicitly(self):
        store = PineconeVectorStore(index_name="index", client=self.fake_client(dimension=768))

        with self.assertRaises(ConfigurationError):
            store.ensure_dimension(384)

    def test_ensure_index_creates_missing_index_and_waits_ready(self):
        client = self.fake_client(names=())
        store = PineconeVectorStore(index_name="index", client=client)

        store.ensure_index(384, ready_timeout_seconds=0)

        self.assertEqual(client.created["dimension"], 384)
        self.assertEqual(client.created["name"], "index")

    def test_wait_ready_fails_explicitly_when_not_ready(self):
        store = PineconeVectorStore(index_name="index", client=self.fake_client(ready=False))

        with self.assertRaises(TimeoutError):
            store.wait_ready(0)


class PlatformSettingsTests(unittest.TestCase):
    def test_from_env_parses_typed_values(self):
        with patch.dict(
            "os.environ",
            {
                "API_PORT": "9100",
                "LLM_TIMEOUT_SECONDS": "42.5",
                "INGEST_DEDUPLICATE_IDENTICAL_CONTENT": "true",
                "CORS_ORIGINS": "http://a.example, http://b.example",
            },
            clear=False,
        ):
            settings = load_settings()

        self.assertEqual(settings.api_port, 9100)
        self.assertEqual(settings.llm_timeout_seconds, 42.5)
        self.assertTrue(settings.ingest_deduplicate_identical_content)
        self.assertEqual(settings.cors_origins, ["http://a.example", "http://b.example"])
        self.assertEqual(settings.worst_case_llm_seconds(), 42.5 + 15.0 + (2 * 42.5 + 15.0))

    def test_negative_timeout_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            PlatformSettings(llm_timeout_seconds=-1)


class LazyEmbeddingsTests(unittest.TestCase):
    def test_model_loads_once_on_first_use_not_at_construction(self):
        constructed = []

        class FakeDelegate:
            def embed_query(self, text):
                return [float(len(text))]

        def fake_factory(**kwargs):
            constructed.append(kwargs)
            return FakeDelegate()

        # Inject a fake langchain_huggingface module so this test runs
        # in lean [test] installs too (Milestone 11 #6): the lazy loader
        # imports it at first use, wherever it resolves from.
        fake_module = types.ModuleType("langchain_huggingface")
        fake_module.HuggingFaceEmbeddings = fake_factory
        with patch.dict(sys.modules, {"langchain_huggingface": fake_module}):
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
        graph.vector_store = SimpleNamespace(
            ping=lambda: True,
            namespace_vector_count=lambda ns: namespaces.get(ns, {}).get("vector_count"),
        )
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
