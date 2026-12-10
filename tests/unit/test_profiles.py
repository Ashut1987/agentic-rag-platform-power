import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from pydantic import ValidationError

from agentic_rag_platform.config import ConfigurationError, PlatformSettings, load_settings
from agentic_rag_platform.domain.profiles import (
    EMBEDDING_CATALOG,
    RERANKER_CATALOG,
    RetrievalProfile,
    bootstrap_general_profile,
)
from agentic_rag_platform.ingestion.chunkers import (
    approximate_token_count,
    build_chunker,
)
from agentic_rag_platform.ingestion.service import _make_vectors
from agentic_rag_platform.providers.embeddings import HuggingFaceEmbeddingProvider
from agentic_rag_platform.retrieval.graph import ProductionAgentGraph
from agentic_rag_platform.retrieval_profiles import (
    load_profile_registry,
    select_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _settings(**overrides):
    values = {
        "retrieval_profile": "bootstrap-general",
        "retrieval_profiles_file": REPO_ROOT / "config" / "retrieval-profiles.yaml",
        "embedding_model": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _profile_payload(**overrides):
    payload = {
        "name": "client-test",
        "version": 1,
        "archetype": "general",
        "chunking": {
            "strategy": "recursive",
            "size_unit": "tokens",
            "chunk_size": 384,
            "overlap": 48,
        },
        "embedding": {"model": "intfloat/multilingual-e5-small"},
        "retrieval": {"mode": "dense", "candidate_k": 20, "final_k": 5},
        "reranking": {"strategy": "lexical"},
    }
    payload.update(overrides)
    return payload


class BuiltinProfileTests(unittest.TestCase):
    def test_bootstrap_general_is_the_generic_default(self):
        profile = bootstrap_general_profile()

        self.assertEqual(profile.profile_id, "bootstrap-general@v1")
        self.assertEqual(profile.chunking.size_unit, "tokens")
        self.assertEqual((profile.chunking.chunk_size, profile.chunking.overlap), (384, 48))
        self.assertEqual(profile.embedding.model, "intfloat/multilingual-e5-small")
        self.assertEqual(profile.embedding.catalog.query_prefix, "query: ")
        self.assertEqual(profile.embedding.catalog.passage_prefix, "passage: ")
        self.assertEqual((profile.retrieval.candidate_k, profile.retrieval.final_k), (20, 5))
        self.assertEqual(profile.max_context_tokens, 1800)

    def test_catalog_models_are_revision_pinned(self):
        for catalog in (EMBEDDING_CATALOG, RERANKER_CATALOG):
            for spec in catalog.values():
                self.assertEqual(len(spec.revision), 40)
                int(spec.revision, 16)  # hex commit SHA
        self.assertEqual(
            EMBEDDING_CATALOG["intfloat/multilingual-e5-small"].revision,
            "614241f622f53c4eeff9890bdc4f31cfecc418b3",  # pragma: allowlist secret
        )

    def test_chunk_tokens_above_embedding_limit_are_rejected(self):
        payload = _profile_payload(embedding={"model": "all-MiniLM-L6-v2"})

        with self.assertRaises(ValidationError):
            RetrievalProfile.model_validate(payload)

    def test_unallowlisted_embedding_model_is_rejected(self):
        payload = _profile_payload(embedding={"model": "some/unknown-model"})

        with self.assertRaises(ValidationError):
            RetrievalProfile.model_validate(payload)

    def test_invalid_candidate_k_is_rejected(self):
        payload = _profile_payload(retrieval={"candidate_k": 7, "final_k": 5})

        with self.assertRaises(ValidationError):
            RetrievalProfile.model_validate(payload)


class RegistryTests(unittest.TestCase):
    def test_shipped_registry_matches_builtins(self):
        registry = load_profile_registry(REPO_ROOT / "config" / "retrieval-profiles.yaml")

        self.assertEqual(set(registry), {"bootstrap-general"})
        self.assertEqual(registry["bootstrap-general"], bootstrap_general_profile())

    def test_missing_registry_file_falls_back_to_builtins(self):
        registry = load_profile_registry(REPO_ROOT / "config" / "does-not-exist.yaml")

        self.assertEqual(set(registry), {"bootstrap-general"})

    def test_partial_client_profile_extends_base_with_deltas_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.yaml"
            path.write_text(
                "profiles:\n"
                "  client-a:\n"
                "    extends: bootstrap-general\n"
                "    version: 2\n"
                "    archetype: legal\n"
                "    chunking:\n"
                "      chunk_size: 512\n"
                "      overlap: 64\n"
                "    retrieval:\n"
                "      candidate_k: 40\n"
                "      final_k: 8\n",
                encoding="utf-8",
            )

            registry = load_profile_registry(path)

        profile = registry["client-a"]
        self.assertEqual(profile.profile_id, "client-a@v2")
        self.assertEqual((profile.chunking.chunk_size, profile.chunking.overlap), (512, 64))
        self.assertEqual((profile.retrieval.candidate_k, profile.retrieval.final_k), (40, 8))
        # Unset dials inherit the base profile.
        self.assertEqual(profile.embedding.model, "intfloat/multilingual-e5-small")
        self.assertEqual(profile.max_context_tokens, 1800)

    def test_select_profile_rejects_unknown_and_mismatched_model(self):
        self.assertEqual(select_profile(_settings()).profile_id, "bootstrap-general@v1")

        with self.assertRaises(ConfigurationError):
            select_profile(_settings(retrieval_profile="legacy-fixed"))
        with self.assertRaises(ConfigurationError):
            select_profile(
                _settings(
                    retrieval_profile="bootstrap-general",
                    embedding_model="all-MiniLM-L6-v2",
                )
            )

    def test_settings_from_env_defaults_to_bootstrap_general(self):
        env = {"RETRIEVAL_PROFILE": "", "EMBEDDING_MODEL": ""}
        with patch.dict("os.environ", env, clear=False):
            settings = load_settings()

        self.assertEqual(settings.embedding_model, "")
        self.assertEqual(select_profile(settings).profile_id, "bootstrap-general@v1")

    def test_platform_settings_defaults_to_bootstrap_general(self):
        settings = PlatformSettings()

        self.assertEqual(settings.retrieval_profile, "bootstrap-general")
        self.assertEqual(settings.embedding_model, "intfloat/multilingual-e5-small")
        self.assertEqual(select_profile(settings).profile_id, "bootstrap-general@v1")


class ChunkerTests(unittest.TestCase):
    @staticmethod
    def _document(content, **metadata):
        base = {
            "source": "doc.txt",
            "title": "doc",
            "document_type": "txt",
            "date": "",
            "section": "",
            "doc_id": "doc-1",
            "doc_version": "v1",
        }
        base.update(metadata)
        return Document(page_content=content, metadata=base)

    def test_recursive_chunker_supports_explicit_char_sizing(self):
        profile = RetrievalProfile.model_validate(
            _profile_payload(
                name="client-chars",
                chunking={
                    "strategy": "recursive",
                    "size_unit": "chars",
                    "chunk_size": 1000,
                    "overlap": 200,
                },
                embedding={"model": "all-MiniLM-L6-v2"},
                retrieval={"mode": "dense", "candidate_k": 8, "final_k": 5},
            )
        )
        chunks = build_chunker(profile).split_documents([self._document("a " * 1500)])

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 1000 for chunk in chunks))
        self.assertTrue(
            all(chunk.metadata["retrieval_profile"] == "client-chars@v1" for chunk in chunks)
        )
        self.assertTrue(all(chunk.metadata["parent_id"] == "doc-1" for chunk in chunks))

    def test_bootstrap_recursive_chunker_uses_token_sizing(self):
        chunks = build_chunker(bootstrap_general_profile()).split_documents(
            [self._document("word " * 1200)]
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(approximate_token_count(chunk.page_content) <= 384 for chunk in chunks))
        self.assertTrue(all(chunk.metadata["chunking_strategy"] == "recursive" for chunk in chunks))

    def test_structure_aware_chunker_stamps_sections_and_parents(self):
        profile = RetrievalProfile.model_validate(
            _profile_payload(
                chunking={
                    "strategy": "structure-aware",
                    "size_unit": "tokens",
                    "chunk_size": 256,
                    "overlap": 32,
                }
            )
        )
        text = (
            "1. General provisions\n"
            + "The operator shall maintain records. " * 40
            + "\n2. Metering\n"
            + "Meters shall be calibrated annually. " * 5
        )

        chunks = build_chunker(profile).split_documents([self._document(text)])

        sections = {chunk.metadata["section"] for chunk in chunks}
        self.assertEqual(sections, {"1. General provisions", "2. Metering"})
        parent_ids = {chunk.metadata["parent_id"] for chunk in chunks}
        self.assertEqual(parent_ids, {"doc-1:s0", "doc-1:s1"})
        self.assertTrue(
            all(chunk.metadata["chunking_strategy"] == "structure-aware" for chunk in chunks)
        )

    def test_vectors_carry_profile_metadata(self):
        class FakeEmbeddings:
            def embed_documents(self, texts):
                return [[0.0] * 3 for _ in texts]

            def embed_query(self, _text):  # pragma: no cover - must not be used
                raise AssertionError("batched embed_documents must be used")

        document = self._document(
            "chunk text",
            parent_id="doc-1:s0",
            retrieval_profile="bootstrap-general@v1",
            profile_version=1,
            chunking_strategy="recursive",
        )

        vectors = _make_vectors([document], FakeEmbeddings())

        metadata = vectors[0]["metadata"]
        self.assertEqual(metadata["parent_id"], "doc-1:s0")
        self.assertEqual(metadata["retrieval_profile"], "bootstrap-general@v1")
        self.assertEqual(metadata["profile_version"], 1)
        self.assertEqual(metadata["chunking_strategy"], "recursive")


class EmbeddingPrefixTests(unittest.TestCase):
    def test_provider_applies_query_and_passage_prefixes(self):
        seen = {}

        def embed_query(text):
            seen["query"] = text
            return [0.0] * 384

        def embed_documents(texts):
            seen["documents"] = list(texts)
            return [[0.0] * 384 for _ in texts]

        provider = HuggingFaceEmbeddingProvider.__new__(HuggingFaceEmbeddingProvider)
        provider.model_name = "intfloat/multilingual-e5-small"
        provider.query_prefix = "query: "
        provider.passage_prefix = "passage: "
        provider.normalize = True
        provider._lazy = SimpleNamespace(embed_query=embed_query, embed_documents=embed_documents)

        provider.embed_query("what is metering?")
        provider.embed_documents(["Meters are calibrated annually."])

        self.assertEqual(seen["query"], "query: what is metering?")
        self.assertEqual(seen["documents"], ["passage: Meters are calibrated annually."])


class ProfileDrivenGraphTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _graph(profile):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.retrieval_profile = profile
        return graph

    async def test_retrieval_uses_candidate_k_and_score_threshold(self):
        profile = RetrievalProfile.model_validate(
            _profile_payload(retrieval={"candidate_k": 40, "final_k": 5, "score_threshold": 0.5})
        )
        graph = self._graph(profile)
        graph.active_namespace_store = SimpleNamespace(read=lambda _ns: "active-ns")
        graph.namespace = "portfolio-documents"
        graph.embeddings = SimpleNamespace(embed_query=lambda _text: [0.0] * 3)
        captured = {}

        def query(_vector, *, top_k, namespace, filter=None):
            captured["top_k"] = top_k
            return [
                {"id": "strong", "score": 0.9, "metadata": {"content": "strong evidence"}},
                {"id": "weak", "score": 0.1, "metadata": {"content": "weak evidence"}},
            ]

        graph.vector_store = SimpleNamespace(query=query)
        state = {"query": "metering?", "sub_queries": ["metering?"], "loop_count": 0}

        result = await graph.retrieval_node(state)

        self.assertEqual(captured["top_k"], 40)
        self.assertEqual([c["id"] for c in result["retrieved_documents"]], ["strong"])

    async def test_rerank_none_preserves_scores_and_respects_final_k(self):
        profile = RetrievalProfile.model_validate(_profile_payload(reranking={"strategy": "none"}))
        graph = self._graph(profile)
        state = {
            "query": "zebra",
            "sub_queries": ["zebra"],
            "retrieved_documents": [
                {"content": "zebra stripes", "score": 0.1},
                {"content": "unrelated", "score": 0.9},
            ],
        }

        result = await graph.rerank_node(state)

        self.assertEqual(result["reranked_documents"][0]["content"], "unrelated")

    async def test_context_budget_limits_assembled_chunks(self):
        graph = self._graph(bootstrap_general_profile())
        big = "x" * 2000  # ~500 estimated tokens each; budget is 1800
        state = {
            "query": "q",
            "sub_queries": ["q"],
            "retrieved_documents": [
                {"content": big, "score": 0.9},
                {"content": big, "score": 0.8},
                {"content": big, "score": 0.7},
                {"content": big, "score": 0.6},
            ],
        }

        result = await graph.rerank_node(state)

        self.assertEqual(len(result["reranked_documents"]), 3)


if __name__ == "__main__":
    unittest.main()
