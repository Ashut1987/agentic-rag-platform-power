import unittest
from types import SimpleNamespace

from pydantic import ValidationError

from agentic_rag_platform.config import ConfigurationError
from agentic_rag_platform.domain.profiles import RetrievalProfile
from agentic_rag_platform.providers.embeddings import build_embedding_provider
from agentic_rag_platform.providers.reranking import CrossEncoderReranker
from agentic_rag_platform.providers.vector_store import KeywordSearchStore, PineconeVectorStore
from agentic_rag_platform.retrieval.graph import ProductionAgentGraph
from agentic_rag_platform.retrieval.service import RetrievalService


def _profile(
    *,
    chunking_strategy="recursive",
    reranking_strategy="lexical",
    max_context_tokens=1800,
    **retrieval_overrides,
):
    retrieval = {"mode": "dense", "candidate_k": 40, "final_k": 5, "score_threshold": 0.5}
    retrieval.update(retrieval_overrides)
    return RetrievalProfile.model_validate(
        {
            "name": "client-test",
            "version": 1,
            "archetype": "general",
            "chunking": {
                "strategy": chunking_strategy,
                "size_unit": "tokens",
                "chunk_size": 384,
                "overlap": 48,
            },
            "embedding": {"model": "intfloat/multilingual-e5-small"},
            "retrieval": retrieval,
            "reranking": {"strategy": reranking_strategy},
            "max_context_tokens": max_context_tokens,
        }
    )


def _match(match_id, score, content, **extra_metadata):
    metadata = {
        "content": content,
        "source": "doc.txt",
        "title": "doc",
        "document_type": "txt",
        "date": "",
        "section": "",
        "doc_id": "d1",
        "doc_version": "v1",
        "chunk_index": 0,
        "retrieval_profile": "client-test@v1",
    }
    metadata.update(extra_metadata)
    return {"id": match_id, "score": score, "metadata": metadata}


class FakeVectorStore:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def query(self, _vector, *, top_k, namespace, filter=None):
        self.calls.append({"top_k": top_k, "namespace": namespace, "filter": filter})
        return self.responses.pop(0)


class HybridFakeStore(FakeVectorStore):
    def __init__(self, responses, keyword_responses):
        super().__init__(responses)
        self.keyword_responses = list(keyword_responses)
        self.keyword_calls = []

    def keyword_query(self, text, *, top_k, namespace, filter=None):
        self.keyword_calls.append({"text": text, "top_k": top_k, "namespace": namespace})
        return self.keyword_responses.pop(0)


def _service(store, profile=None):
    return RetrievalService(
        vector_store=store,
        embeddings=SimpleNamespace(embed_query=lambda _text: [0.0] * 3),
        active_namespace_store=SimpleNamespace(read=lambda _ns: "active-ns"),
        namespace="portfolio-documents",
        profile=profile or _profile(),
    )


class RetrievalServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_retrieve_applies_candidate_k_threshold_filter_and_dedupe(self):
        store = FakeVectorStore(
            [
                [_match("strong", 0.9, "strong evidence"), _match("weak", 0.1, "weak evidence")],
                [_match("strong", 0.95, "strong evidence, better score")],
            ]
        )
        service = _service(store)

        chunks = await service.retrieve(
            ["first query", "second query"], document_type="txt", source="doc.txt"
        )

        self.assertEqual([chunk["id"] for chunk in chunks], ["strong"])
        self.assertEqual(chunks[0]["score"], 0.95)
        self.assertEqual(store.calls[0]["top_k"], 40)
        self.assertEqual(store.calls[0]["namespace"], "active-ns")
        self.assertEqual(
            store.calls[0]["filter"],
            {"document_type": {"$eq": "txt"}, "source": {"$eq": "doc.txt"}},
        )

    async def test_stamped_profile_mismatch_fails_explicitly(self):
        store = FakeVectorStore(
            [[_match("chunk", 0.9, "evidence", retrieval_profile="bootstrap-general@v1")]]
        )
        service = _service(store)

        with self.assertRaises(ConfigurationError) as caught:
            await service.retrieve(["query"])

        self.assertIn("bootstrap-general@v1", str(caught.exception))
        self.assertIn("Re-ingest", str(caught.exception))

    async def test_unstamped_chunks_are_allowed_for_legacy_corpora(self):
        store = FakeVectorStore([[_match("chunk", 0.9, "evidence", retrieval_profile="")]])
        service = _service(store)

        chunks = await service.retrieve(["query"])

        self.assertEqual([chunk["id"] for chunk in chunks], ["chunk"])

    async def test_rerank_lexical_uses_active_query_and_context_budget(self):
        service = _service(FakeVectorStore([]))
        chunks = [
            {"content": "apple orchard fruit", "score": 0.0},
            {"content": "zebra stripes animal", "score": 0.0},
        ]

        ranked = await service.rerank("rewritten zebra query", chunks)  # type: ignore[arg-type]

        self.assertEqual(ranked[0]["content"], "zebra stripes animal")

    async def test_search_combines_retrieve_and_rerank(self):
        store = FakeVectorStore([[_match("chunk", 0.9, "metering evidence")]])
        service = _service(store)

        results = await service.search(["metering?"], query_for_rerank="metering?")

        self.assertEqual([chunk["id"] for chunk in results], ["chunk"])

    async def test_hybrid_fuses_dense_and_keyword_with_rrf(self):
        store = HybridFakeStore(
            [[_match("a", 0.9, "alpha doc"), _match("b", 0.8, "beta doc")]],
            [[_match("b", 5.0, "beta doc"), _match("c", 4.0, "gamma doc")]],
        )
        service = _service(store, profile=_profile(mode="hybrid", score_threshold=None))

        chunks = await service.retrieve(["beta query"])

        # b ranks first: present at dense#2 and keyword#1 under RRF.
        self.assertEqual([chunk["id"] for chunk in chunks], ["b", "a", "c"])
        self.assertGreater(chunks[0]["score"], chunks[1]["score"])
        self.assertEqual(store.keyword_calls[0]["text"], "beta query")

    async def test_hybrid_without_keyword_leg_falls_back_to_dense(self):
        store = FakeVectorStore([[_match("a", 0.9, "alpha doc")]])
        service = _service(store, profile=_profile(mode="hybrid", score_threshold=None))

        chunks = await service.retrieve(["alpha query"])

        self.assertEqual([chunk["id"] for chunk in chunks], ["a"])

    async def test_cross_encoder_reranker_rescores_candidates(self):
        seen_pairs = []

        class FakeCrossEncoder:
            def predict(self, pairs):
                seen_pairs.extend(pairs)
                return [10.0 if "zebra" in content else 0.0 for _query, content in pairs]

        service = _service(FakeVectorStore([]))
        service.reranker = CrossEncoderReranker(
            "BAAI/bge-reranker-base",
            revision="2cfc18c9415c912f9d8155881c133215df768a70",  # pragma: allowlist secret
            model_factory=lambda _name, revision=None: FakeCrossEncoder(),
        )
        chunks = [
            {"content": "apple orchard fruit", "score": 0.9},
            {"content": "zebra stripes animal", "score": 0.1},
        ]

        ranked = await service.rerank("zebra", chunks)  # type: ignore[arg-type]

        self.assertEqual(ranked[0]["content"], "zebra stripes animal")
        self.assertEqual(ranked[0]["score"], 10.0)
        self.assertEqual(len(seen_pairs), 2)

    def test_onnx_cross_encoder_reranker_scores_pairs(self):
        import numpy as np

        from agentic_rag_platform.providers.reranking import OnnxCrossEncoderReranker

        class FakeEncoding:
            def __init__(self, ids, type_ids):
                self.ids = ids
                self.attention_mask = [1] * len(ids)
                self.type_ids = type_ids

        class FakeTokenizer:
            def token_to_id(self, _token):
                return 0

            def encode(self, query, content):
                ids = [1, len(query), len(content)]
                return FakeEncoding(ids, [0, 0, 1])

        class FakeInput:
            def __init__(self, name):
                self.name = name

        class FakeSession:
            def get_inputs(self):
                return [FakeInput("input_ids"), FakeInput("token_type_ids")]

            def run(self, _outputs, feed):
                # Higher logit for the row whose content mentions zebra.
                scores = []
                for row in feed["input_ids"]:
                    scores.append([2.0 if 6 in row else -1.0])
                return [np.array(scores, dtype=np.float64)]

        chunks = [
            {"content": "apple orchard fruit", "score": 0.9},
            {"content": "zebra!", "score": 0.1},
        ]
        # len("zebra!") == 6 triggers the high logit in the fake session.
        reranker = OnnxCrossEncoderReranker(
            "BAAI/bge-reranker-base",
            revision="2cfc18c9415c912f9d8155881c133215df768a70",  # pragma: allowlist secret
            session_factory=lambda _name, revision=None: FakeSession(),
            tokenizer_factory=lambda _name, revision=None: FakeTokenizer(),
        )

        ranked = reranker.rerank("animals?", chunks)

        self.assertEqual(ranked[0]["content"], "zebra!")
        self.assertGreater(ranked[0]["score"], 0.8)
        self.assertLess(ranked[1]["score"], 0.3)

    def test_cross_encoder_profile_requires_allowlisted_model(self):
        base = {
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
            "retrieval": {"mode": "hybrid", "candidate_k": 20, "final_k": 5},
        }
        with self.assertRaises(ValidationError):
            RetrievalProfile.model_validate({**base, "reranking": {"strategy": "cross-encoder"}})
        with self.assertRaises(ValidationError):
            RetrievalProfile.model_validate(
                {
                    **base,
                    "reranking": {
                        "strategy": "cross-encoder",
                        "model": "some/unknown-reranker",
                    },
                }
            )
        with self.assertRaises(ValidationError):
            RetrievalProfile.model_validate(
                {
                    **base,
                    "reranking": {
                        "strategy": "lexical",
                        "model": "BAAI/bge-reranker-base",
                    },
                }
            )

    def test_onnx_embedding_provider_pools_and_normalizes(self):
        import numpy as np

        from agentic_rag_platform.providers.embeddings import OnnxEmbeddingProvider

        class FakeEncoding:
            def __init__(self, ids):
                self.ids = ids
                self.attention_mask = [1] * len(ids)

        class FakeTokenizer:
            def token_to_id(self, _token):
                return 0

            def encode_batch(self, texts, add_special_tokens=True):
                return [FakeEncoding([1, len(text)]) for text in texts]

        class FakeInput:
            name = "input_ids"

        class FakeSession:
            def get_inputs(self):
                return [FakeInput()]

            def run(self, _outputs, feed):
                ids = feed["input_ids"].astype(np.float64)
                hidden = np.stack([ids, ids * 2, np.ones_like(ids)], axis=-1)
                return [hidden]

        provider = OnnxEmbeddingProvider(
            "intfloat/multilingual-e5-small",
            revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",  # pragma: allowlist secret
            query_prefix="query: ",
            passage_prefix="passage: ",
            normalize=True,
            session_factory=lambda _name, revision=None: FakeSession(),
            tokenizer_factory=lambda _name, revision=None: FakeTokenizer(),
        )

        query_vector = provider.embed_query("leave")
        doc_vectors = provider.embed_documents(["leave policy", "payroll dates"])

        self.assertEqual(len(query_vector), 3)
        self.assertEqual(len(doc_vectors), 2)
        self.assertAlmostEqual(sum(v * v for v in query_vector), 1.0, places=6)
        self.assertEqual(provider.dimension(), 3)

    def test_bge_m3_embedding_profile_builds_lazy_provider(self):
        profile = RetrievalProfile.model_validate(
            {
                "name": "client-test",
                "version": 1,
                "archetype": "general",
                "chunking": {
                    "strategy": "recursive",
                    "size_unit": "tokens",
                    "chunk_size": 512,
                    "overlap": 64,
                },
                "embedding": {"model": "BAAI/bge-m3"},
                "retrieval": {"mode": "dense", "candidate_k": 20, "final_k": 5},
                "reranking": {"strategy": "cross-encoder", "model": "BAAI/bge-reranker-v2-m3"},
            }
        )

        provider = build_embedding_provider(profile)

        self.assertEqual(type(provider).__name__, "OnnxEmbeddingProvider")
        self.assertEqual(provider.model_name, "BAAI/bge-m3")
        self.assertTrue(provider.normalize)
        self.assertEqual(provider.query_prefix, "")
        self.assertEqual(
            provider.revision,
            "5617a9f61b028005a4858fdac845db406aefb181",  # pragma: allowlist secret
        )
        self.assertFalse(provider.is_loaded)

    def test_pinecone_store_has_no_keyword_leg(self):
        store = PineconeVectorStore.__new__(PineconeVectorStore)

        self.assertFalse(isinstance(store, KeywordSearchStore))

    @staticmethod
    def _chunk(content, score, parent_id):
        return {
            "id": content,
            "doc_id": "d1",
            "doc_version": "v1",
            "content": content,
            "source": "doc.txt",
            "title": "doc",
            "document_type": "txt",
            "date": "",
            "section": "",
            "chunk_index": 0,
            "score": score,
            "parent_id": parent_id,
            "chunking_strategy": "structure-aware",
        }

    async def test_parent_expansion_merges_sibling_chunks(self):
        service = _service(
            FakeVectorStore([]),
            profile=_profile(chunking_strategy="structure-aware", reranking_strategy="none"),
        )
        chunks = [
            self._chunk("Section A part one", 0.9, "d1:s0"),
            self._chunk("Section A part two", 0.8, "d1:s0"),
            self._chunk("Section B only", 0.7, "d1:s1"),
        ]

        ranked = await service.rerank("q", chunks)  # type: ignore[arg-type]

        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["content"], "Section A part one\n\nSection A part two")
        self.assertEqual(ranked[1]["content"], "Section B only")

    async def test_parent_expansion_respects_context_budget(self):
        service = _service(
            FakeVectorStore([]),
            profile=_profile(
                chunking_strategy="structure-aware",
                reranking_strategy="none",
                max_context_tokens=12,
            ),
        )
        chunks = [
            self._chunk("Section A part one", 0.9, "d1:s0"),
            self._chunk("Section A part two", 0.8, "d1:s0"),
            self._chunk("Section B only", 0.7, "d1:s1"),
        ]

        ranked = await service.rerank("q", chunks)  # type: ignore[arg-type]

        self.assertEqual(len(ranked), 1)

    async def test_recursive_profile_does_not_expand_parents(self):
        service = _service(FakeVectorStore([]), profile=_profile(reranking_strategy="none"))
        chunks = [
            self._chunk("first chunk", 0.9, "d1"),
            self._chunk("second chunk", 0.8, "d1"),
        ]

        ranked = await service.rerank("q", chunks)  # type: ignore[arg-type]

        self.assertEqual([chunk["content"] for chunk in ranked], ["first chunk", "second chunk"])

    async def test_graph_nodes_delegate_to_service(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.vector_store = FakeVectorStore([[_match("chunk", 0.9, "metering evidence")]])
        graph.embeddings = SimpleNamespace(embed_query=lambda _text: [0.0] * 3)
        graph.active_namespace_store = SimpleNamespace(read=lambda _ns: "active-ns")
        graph.namespace = "portfolio-documents"
        graph.retrieval_profile = _profile()

        retrieved = await graph.retrieval_node(
            {"query": "metering?", "sub_queries": ["metering?"], "loop_count": 0}
        )
        reranked = await graph.rerank_node(
            {
                "query": "metering?",
                "sub_queries": ["metering?"],
                "retrieved_documents": retrieved["retrieved_documents"],
            }
        )

        self.assertIsInstance(graph.retrieval_service, RetrievalService)
        self.assertEqual([c["id"] for c in reranked["reranked_documents"]], ["chunk"])


if __name__ == "__main__":
    unittest.main()
