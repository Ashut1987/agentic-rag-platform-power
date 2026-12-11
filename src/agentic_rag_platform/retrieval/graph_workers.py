"""Graph-node workers (Milestone 7 #2).

Registers the existing ProductionAgentGraph node methods as versioned
WorkerSpecs without changing their behaviour: handlers adapt the
GraphState dict through Pydantic DTOs (extra keys pass through, unset
fields are omitted on the way back so partial state updates keep their
exact merge semantics). The graph builds its nodes through the
registry, so a test (or a future pipeline) can substitute any node by
name/version via `WorkerRegistry.replace`.
"""

import inspect
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, ConfigDict

from ..domain.workers import BudgetClass, WorkerKind, WorkerRegistry, WorkerSpec
from .query_planner import (
    IntentPlanInput,
    IntentPlanOutput,
    RewriteFallbackInput,
    RewriteFallbackOutput,
    intent_plan_handler,
    rewrite_fallback_handler,
)


class GraphWorkerInput(BaseModel):
    """State snapshot handed to a graph-node worker."""

    model_config = ConfigDict(extra="allow")

    query: Optional[str] = None
    document_type: Optional[str] = None
    source: Optional[str] = None
    tenant_id: Optional[str] = None
    tenant_slug: Optional[str] = None
    sub_queries: Optional[List[str]] = None
    retrieved_documents: Optional[List[Dict[str, Any]]] = None
    reranked_documents: Optional[List[Dict[str, Any]]] = None
    generation: Optional[str] = None
    loop_count: Optional[int] = None
    critic_verdict: Optional[Dict[str, Any]] = None
    critic_malformed: Optional[bool] = None
    rejected: Optional[bool] = None


class GraphWorkerOutput(BaseModel):
    """Partial state update returned by a graph-node worker."""

    model_config = ConfigDict(extra="allow")

    query: Optional[str] = None
    document_type: Optional[str] = None
    source: Optional[str] = None
    tenant_id: Optional[str] = None
    tenant_slug: Optional[str] = None
    sub_queries: Optional[List[str]] = None
    retrieved_documents: Optional[List[Dict[str, Any]]] = None
    reranked_documents: Optional[List[Dict[str, Any]]] = None
    generation: Optional[str] = None
    loop_count: Optional[int] = None
    critic_verdict: Optional[Dict[str, Any]] = None
    critic_malformed: Optional[bool] = None
    rejected: Optional[bool] = None


def _wrap_node(method: Callable) -> Callable:
    async def handler(payload: GraphWorkerInput) -> GraphWorkerOutput:
        state = payload.model_dump(exclude_none=True)
        result = method(state)
        if inspect.isawaitable(result):
            result = await result
        return GraphWorkerOutput.model_validate(result or {})

    return handler


def register_graph_workers(graph: Any, registry: Optional[WorkerRegistry] = None) -> WorkerRegistry:
    """Register the ProductionAgentGraph node methods as workers."""
    registry = registry or WorkerRegistry()
    llm_timeout = float(getattr(graph, "llm_timeout_seconds", 30.0))
    critic_timeout = float(getattr(graph, "critic_timeout_seconds", 15.0))
    specs = [
        WorkerSpec(
            name="intent_routing",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_wrap_node(graph.intent_routing_node),
            tenant_scoped=True,
        ),
        WorkerSpec(
            name="retrieval",
            version="1.0.0",
            kind=WorkerKind.HYBRID,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_wrap_node(graph.retrieval_node),
            # Headroom for cold embedding-model load on first use, so
            # governance timeouts don't fail a healthy first query.
            timeout_s=120.0,
            tenant_scoped=True,
        ),
        WorkerSpec(
            name="rerank",
            version="1.0.0",
            kind=WorkerKind.HYBRID,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_wrap_node(graph.rerank_node),
            timeout_s=120.0,
            tenant_scoped=True,
        ),
        WorkerSpec(
            name="generator",
            version="1.0.0",
            kind=WorkerKind.LLM,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_wrap_node(graph.generation_node),
            timeout_s=llm_timeout,
            budget_class=BudgetClass.LLM_CALLS,
            tenant_scoped=True,
        ),
        WorkerSpec(
            name="critic",
            version="1.0.0",
            kind=WorkerKind.LLM,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_wrap_node(graph.critic_node),
            timeout_s=critic_timeout,
            budget_class=BudgetClass.LLM_CALLS,
            tenant_scoped=True,
        ),
        WorkerSpec(
            name="rewrite",
            version="1.0.0",
            kind=WorkerKind.LLM,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_wrap_node(graph.rewrite_node),
            timeout_s=llm_timeout,
            budget_class=BudgetClass.LLM_CALLS,
            tenant_scoped=True,
        ),
        WorkerSpec(
            name="reject",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_wrap_node(graph.reject_node),
            tenant_scoped=True,
        ),
    ]
    for spec in specs:
        registry.register(spec)
    # Query-planner utilities (Milestone 9 #2): deterministic script
    # workers the graph nodes compose; no tenant data involved.
    registry.register(
        WorkerSpec(
            name="intent_plan",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=IntentPlanInput,
            output_schema=IntentPlanOutput,
            handler=intent_plan_handler,
        )
    )
    registry.register(
        WorkerSpec(
            name="rewrite_fallback",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=RewriteFallbackInput,
            output_schema=RewriteFallbackOutput,
            handler=rewrite_fallback_handler,
        )
    )
    return registry
