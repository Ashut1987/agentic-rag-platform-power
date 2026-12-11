"""Query planner utility tests (Milestone 9 #2): deterministic
intent/rewrite-fallback units extracted from the graph nodes, plus
node-level integration proving identical behaviour.
"""

import unittest
from types import SimpleNamespace

from langchain_core.runnables import RunnableLambda

from agentic_rag_platform.domain.workers import run_worker
from agentic_rag_platform.retrieval.graph import ProductionAgentGraph
from agentic_rag_platform.retrieval.graph_workers import register_graph_workers
from agentic_rag_platform.retrieval.query_planner import (
    IntentPlanInput,
    RewriteFallbackInput,
    fallback_rewrite_query,
    plan_intent_query,
)


class PurePlannerTests(unittest.TestCase):
    def test_intent_plan_single_subquery(self):
        planned = plan_intent_query("annual leave?")
        self.assertEqual(planned.sub_queries, ["annual leave?"])
        self.assertEqual(planned.loop_count, 0)

    def test_distinct_rewrite_passes_through_stripped(self):
        self.assertEqual(
            fallback_rewrite_query(
                query="leave?",
                rewritten="  annual leave carry forward rules  ",
                unsupported_claims=["x"],
                context="ctx",
            ),
            "annual leave carry forward rules",
        )

    def test_empty_rewrite_uses_unsupported_claims_gap(self):
        self.assertEqual(
            fallback_rewrite_query(
                query="leave?",
                rewritten="",
                unsupported_claims=["missing date", "cap"],
                context="ignored",
            ),
            "leave? missing date cap",
        )

    def test_same_as_query_rewrite_falls_back_to_context(self):
        result = fallback_rewrite_query(
            query="Leave?",
            rewritten="leave?",
            unsupported_claims=[],
            context="  handbook section 1.2 carry forward  ",
        )
        self.assertEqual(result, "Leave? handbook section 1.2 carry forward")

    def test_no_gap_evidence_uses_default_phrase(self):
        self.assertEqual(
            fallback_rewrite_query(query="q", rewritten=" ", unsupported_claims=[], context=""),
            "q supporting evidence and details",
        )

    def test_gap_truncated_to_200_chars(self):
        result = fallback_rewrite_query(
            query="q", rewritten="", unsupported_claims=["x" * 300], context=""
        )
        self.assertEqual(result, "q " + "x" * 200)


class PlannerWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_registered_planner_workers_run(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        registry = register_graph_workers(graph)

        planned = await run_worker(
            registry.resolve("intent_plan", "1.0.0"), IntentPlanInput(query="abc?")
        )
        self.assertEqual(planned.sub_queries, ["abc?"])

        fallback = await run_worker(
            registry.resolve("rewrite_fallback", "1.0.0"),
            RewriteFallbackInput(
                query="abc?", rewritten="", unsupported_claims=["gap"], context=""
            ),
        )
        self.assertEqual(fallback.rewritten_query, "abc? gap")


class GraphNodeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_intent_routing_node_composes_planner(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        result = await graph.intent_routing_node({"query": "annual leave?"})
        self.assertEqual(result, {"sub_queries": ["annual leave?"], "loop_count": 0})

    async def test_rewrite_node_empty_model_output_uses_gap_fallback(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.generator_llm = RunnableLambda(
            lambda _prompt: SimpleNamespace(content="", usage_metadata={}, response_metadata={})
        )
        state = {
            "query": "leave days?",
            "generation": "draft",
            "reranked_documents": [{"content": "handbook text"}],
            "critic_verdict": {"unsupported_claims": ["missing cap"]},
            "loop_count": 0,
        }
        result = await graph.rewrite_node(state)
        self.assertEqual(result["sub_queries"], ["leave days? missing cap"])
        self.assertEqual(result["loop_count"], 1)

    async def test_rewrite_node_keeps_distinct_model_rewrite(self):
        graph = ProductionAgentGraph.__new__(ProductionAgentGraph)
        graph.generator_llm = RunnableLambda(
            lambda _prompt: SimpleNamespace(
                content="carry forward limit", usage_metadata={}, response_metadata={}
            )
        )
        state = {
            "query": "leave days?",
            "generation": "draft",
            "reranked_documents": [{"content": "handbook text"}],
            "critic_verdict": {"unsupported_claims": ["missing cap"]},
            "loop_count": 2,
        }
        result = await graph.rewrite_node(state)
        self.assertEqual(result["sub_queries"], ["carry forward limit"])
        self.assertEqual(result["loop_count"], 3)


if __name__ == "__main__":
    unittest.main()
