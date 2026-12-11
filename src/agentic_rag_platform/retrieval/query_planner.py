"""Query planner utilities (Milestone 9 #2).

Deterministic units extracted verbatim from the graph nodes:
intent-routing sub-query formation and the rewrite node's
evidence-gap fallback. The graph nodes compose these as registered
script workers (`intent_plan`, `rewrite_fallback` in
`graph_workers.register_graph_workers`); behaviour is identical to
the previous inline logic — routing/rewrite tests are the net.
"""

from typing import List

from pydantic import BaseModel, Field


class IntentPlanInput(BaseModel):
    query: str


class IntentPlanOutput(BaseModel):
    sub_queries: List[str]
    loop_count: int = 0


class RewriteFallbackInput(BaseModel):
    query: str
    rewritten: str = ""
    unsupported_claims: List[str] = Field(default_factory=list)
    context: str = ""


class RewriteFallbackOutput(BaseModel):
    rewritten_query: str


def plan_intent_query(query: str) -> IntentPlanOutput:
    """Single-sub-query plan for the original user query."""
    return IntentPlanOutput(sub_queries=[query], loop_count=0)


def fallback_rewrite_query(
    *,
    query: str,
    rewritten: str,
    unsupported_claims: List[str],
    context: str,
) -> str:
    """Return the model's rewrite, or a gap-augmented query when the
    rewrite is empty or merely repeats the original question."""
    candidate = rewritten.strip()
    if not candidate or candidate.casefold() == query.casefold():
        evidence_gap = " ".join(unsupported_claims)
        if not evidence_gap:
            evidence_gap = context[:200].strip() or "supporting evidence and details"
        return f"{query} {evidence_gap[:200]}".strip()
    return candidate


def intent_plan_handler(payload: IntentPlanInput) -> IntentPlanOutput:
    return plan_intent_query(payload.query)


def rewrite_fallback_handler(payload: RewriteFallbackInput) -> RewriteFallbackOutput:
    return RewriteFallbackOutput(
        rewritten_query=fallback_rewrite_query(
            query=payload.query,
            rewritten=payload.rewritten,
            unsupported_claims=payload.unsupported_claims,
            context=payload.context,
        )
    )
