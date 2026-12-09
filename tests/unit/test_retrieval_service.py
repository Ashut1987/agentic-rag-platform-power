import unittest
from types import SimpleNamespace

from agentic_rag_platform.config import ConfigurationError
from agentic_rag_platform.domain.profiles import RetrievalProfile
from agentic_rag_platform.retrieval.graph import ProductionAgentGraph
from agentic_rag_platform.retrieval.service import RetrievalService


def _profile(**retrieval_overrides):
    retrieval = {"mode": "dense", "candidate_k": 40, "final_k": 5, "score_threshold": 0.5}
    retrieval.update(retrieval_overrides)
    return RetrievalProfile.model_validate(
        {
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
            "retrieval": retrieval,
            "reranking": {"strategy": "lexical"},
            "max_context_tokens": 1800,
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
