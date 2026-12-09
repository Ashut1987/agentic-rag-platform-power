import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Literal, Optional, TypedDict
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langgraph.graph import END, StateGraph

from ..config import ConfigurationError, PlatformSettings, load_settings
from ..observability.tracing import record_llm_usage, set_attributes, trace_span
from ..providers.embeddings import build_embedding_provider
from ..providers.llm import build_openai_compatible_model
from ..providers.vector_store import PineconeVectorStore
from ..retrieval_profiles import select_profile
from ..storage.active_namespace import ActiveNamespaceStore

load_dotenv()
logger = logging.getLogger(__name__)


class RetrievedChunk(TypedDict):
    id: str
    doc_id: str
    doc_version: str
    content: str
    source: str
    title: str
    document_type: str
    date: str
    section: str
    chunk_index: int
    score: float


class GraphState(TypedDict, total=False):
    query: str
    document_type: Literal["txt", "pdf", "docx"]
    source: str
    sub_queries: List[str]
    retrieved_documents: List[RetrievedChunk]
    reranked_documents: List[RetrievedChunk]
    generation: str
    loop_count: int
    critic_verdict: Dict[str, Any]
    rejected: bool


def parse_critic_verdict(value: str) -> Dict[str, Any]:
    candidate = value.strip()
    fenced_json = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced_json:
        candidate = fenced_json.group(1).strip()
    try:
        verdict = json.loads(candidate)
    except (TypeError, json.JSONDecodeError):
        return {
            "groundedness": False,
            "relevance": False,
            "insufficient_evidence": True,
            "unsupported_claims": [],
        }

    if (
        isinstance(verdict, dict)
        and type(verdict.get("insufficient_evidence")) is list
        and not verdict["insufficient_evidence"]
    ):
        verdict["insufficient_evidence"] = False

    required_bools = ("groundedness", "relevance", "insufficient_evidence")
    if (
        not isinstance(verdict, dict)
        or any(type(verdict.get(key)) is not bool for key in required_bools)
        or not isinstance(verdict.get("unsupported_claims"), list)
        or any(not isinstance(claim, str) for claim in verdict["unsupported_claims"])
    ):
        return {
            "groundedness": False,
            "relevance": False,
            "insufficient_evidence": True,
            "unsupported_claims": [],
        }
    return verdict


def _local_health_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parsed.scheme, parsed.netloc, path + "/health", "", ""))


def _trace_node(name: str, fn):
    """Wrap a graph node so each execution is a span with result signals."""

    async def wrapped(state):
        with trace_span(f"graph.{name}", {"graph.node": name}) as span:
            result = await fn(state)
            observed: dict = {}
            if "retrieved_documents" in result:
                observed["retrieval.count"] = len(result["retrieved_documents"])
            if "reranked_documents" in result:
                observed["retrieval.reranked_count"] = len(result["reranked_documents"])
            if "rejected" in result:
                observed["critic.rejected"] = bool(result["rejected"])
            if "critic_verdict" in result:
                verdict = result["critic_verdict"]
                observed["critic.groundedness"] = bool(verdict.get("groundedness"))
                observed["critic.relevance"] = bool(verdict.get("relevance"))
                observed["critic.insufficient_evidence"] = bool(
                    verdict.get("insufficient_evidence")
                )
            if "loop_count" in result:
                observed["graph.loop_count"] = int(result["loop_count"])
            set_attributes(span, observed)
            return result

    return wrapped


class ProductionAgentGraph:
    def __init__(self, settings: Optional[PlatformSettings] = None) -> None:
        self.settings = settings or load_settings()
        if not self.settings.pinecone_api_key:
            raise ConfigurationError("PINECONE_API_KEY must be configured.")

        self.index_name = self.settings.index_name
        self.namespace = self.settings.pinecone_namespace
        self.active_namespace_store = ActiveNamespaceStore(self.settings.active_namespace_file)
        self.local_model_base_url = self.settings.local_model_base_url
        self.retrieval_profile = select_profile(self.settings)
        if self.retrieval_profile.retrieval.mode != "dense":
            raise ConfigurationError(
                f"Retrieval profile {self.retrieval_profile.profile_id} requests "
                f"{self.retrieval_profile.retrieval.mode!r} retrieval, which arrives "
                "with the pgvector adapter (Milestone 3 PR-C); use a dense profile for now."
            )
        # Lazy: the embedding model downloads/loads on first use, not at startup.
        self.embeddings = build_embedding_provider(self.retrieval_profile)
        self.vector_store = PineconeVectorStore(
            index_name=self.index_name,
            region=self.settings.pinecone_region,
            api_key=self.settings.pinecone_api_key,
        )
        self.llm_timeout_seconds = self.settings.llm_timeout_seconds
        self.critic_timeout_seconds = self.settings.critic_timeout_seconds
        self.max_rewrites = self.settings.max_query_rewrites
        self.generator_llm = build_openai_compatible_model(
            base_url=self.local_model_base_url,
            api_key=self.settings.local_model_api_key,
            model=self.settings.generator_model,
            temperature=0.3,
            timeout=self.llm_timeout_seconds,
        )
        self.critic_llm = build_openai_compatible_model(
            base_url=self.local_model_base_url,
            api_key=self.settings.local_model_api_key,
            model=self.settings.critic_model,
            temperature=0.0,
            timeout=self.critic_timeout_seconds,
        )

    def worst_case_llm_seconds(self) -> float:
        """Return the worst-case LLM time for one retrieve_answer request."""
        rewrite_cycle = (2 * self.llm_timeout_seconds) + self.critic_timeout_seconds
        return (
            self.llm_timeout_seconds
            + self.critic_timeout_seconds
            + (self.max_rewrites * rewrite_cycle)
        )

    async def intent_routing_node(self, state: GraphState) -> Dict[str, Any]:
        return {"sub_queries": [state["query"]], "loop_count": 0}

    async def retrieval_node(self, state: GraphState) -> Dict[str, Any]:
        chunks_by_id: Dict[str, RetrievedChunk] = {}
        active_namespace = self.active_namespace_store.read(self.namespace)
        for sub_query in state["sub_queries"]:
            query_vector = await asyncio.to_thread(self.embeddings.embed_query, sub_query)
            metadata_filter = {}
            if state.get("document_type"):
                metadata_filter["document_type"] = {"$eq": state["document_type"]}
            if state.get("source"):
                metadata_filter["source"] = {"$eq": state["source"]}
            profile = getattr(self, "retrieval_profile", None)
            candidate_k = profile.retrieval.candidate_k if profile else 8
            score_threshold = profile.retrieval.score_threshold if profile else None
            matches = await asyncio.to_thread(
                self.vector_store.query,
                query_vector,
                top_k=candidate_k,
                namespace=active_namespace,
                filter=metadata_filter or None,
            )
            for match in matches:
                if (
                    score_threshold is not None
                    and float(match.get("score") or 0.0) < score_threshold
                ):
                    continue
                metadata = match.get("metadata") or {}
                content = metadata.get("content")
                if not content:
                    continue
                chunk_id = str(match.get("id", ""))
                chunk: RetrievedChunk = {
                    "id": chunk_id,
                    "doc_id": str(metadata.get("doc_id", "")),
                    "doc_version": str(metadata.get("doc_version", "")),
                    "content": str(content),
                    "source": str(metadata.get("source", "unknown")),
                    "title": str(metadata.get("title", metadata.get("source", "unknown"))),
                    "document_type": str(metadata.get("document_type", "")),
                    "date": str(metadata.get("date", "")),
                    "section": str(metadata.get("section", "")),
                    "chunk_index": int(metadata.get("chunk_index", 0)),
                    "score": float(match.get("score") or 0.0),
                }
                previous = chunks_by_id.get(chunk_id)
                if previous is None or chunk["score"] > previous["score"]:
                    chunks_by_id[chunk_id] = chunk
        ordered_chunks = sorted(
            chunks_by_id.values(), key=lambda chunk: chunk["score"], reverse=True
        )
        return {"retrieved_documents": ordered_chunks}

    async def rerank_node(self, state: GraphState) -> Dict[str, Any]:
        profile = getattr(self, "retrieval_profile", None)
        final_k = profile.retrieval.final_k if profile else 5
        ranked_chunks = list(state.get("retrieved_documents", []))
        if profile is None or profile.reranking.strategy == "lexical":
            # Lexical reranking must follow the (possibly rewritten) query that
            # produced these candidates, not the original user query.
            active_query = state["sub_queries"][-1] if state.get("sub_queries") else state["query"]
            query_terms = set(re.findall(r"\w+", active_query.lower()))
            rescored = []
            for chunk in ranked_chunks:
                content_terms = set(re.findall(r"\w+", chunk["content"].lower()))
                lexical_overlap = len(query_terms & content_terms) / max(len(query_terms), 1)
                rescored.append({**chunk, "score": chunk["score"] + 0.25 * lexical_overlap})
            ranked_chunks = rescored
        ranked_chunks.sort(key=lambda chunk: chunk["score"], reverse=True)

        selected: List[RetrievedChunk] = []
        context_tokens = 0
        max_context_tokens = profile.max_context_tokens if profile else None
        for chunk in ranked_chunks:
            if len(selected) >= final_k:
                break
            estimate = max(1, (len(chunk["content"]) + 3) // 4)
            if (
                max_context_tokens is not None
                and selected
                and context_tokens + estimate > max_context_tokens
            ):
                continue
            selected.append(chunk)
            context_tokens += estimate
        return {"reranked_documents": selected}

    async def generation_node(self, state: GraphState) -> Dict[str, Any]:
        context = "\n\n".join(
            f"[{chunk['source']}#{chunk['chunk_index']}] {chunk['content']}"
            for chunk in state.get("reranked_documents", [])
        )
        prompt = PromptTemplate.from_template(
            "Answer the question using only the supplied context. If the context "
            "does not contain the answer, say that there is insufficient evidence.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        )
        with trace_span("llm.generate", {"llm.operation": "generate"}) as span:
            response = await (prompt | self.generator_llm).ainvoke(
                {"context": context, "question": state["query"]}
            )
            record_llm_usage(
                span,
                response,
                prompt_text=prompt.format(context=context, question=state["query"]),
                operation="generate",
            )
        return {"generation": str(response.content)}

    async def critic_node(self, state: GraphState) -> Dict[str, Any]:
        context = "\n\n".join(
            f"[{chunk['source']}#{chunk['chunk_index']}] {chunk['content']}"
            for chunk in state.get("reranked_documents", [])
        )
        prompt = PromptTemplate.from_template(
            "Evaluate the draft only against the supplied context. Return exactly one "
            "JSON object without markdown fences. groundedness, relevance, and "
            "insufficient_evidence must each be the JSON boolean true or false, never "
            "an array or string. unsupported_claims must be an array of strings. "
            'Example: {{"groundedness": true, "relevance": true, '
            '"insufficient_evidence": false, "unsupported_claims": []}}. '
            "groundedness is true only "
            "when every factual claim is supported. relevance is true only when the "
            "answer addresses the question. insufficient_evidence is true when the "
            "context cannot support a reliable answer.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\n\nDraft:\n{generation}\n\nJSON:"
        )
        prompt_text = prompt.format(
            context=context, question=state["query"], generation=state["generation"]
        )
        with trace_span("llm.critic", {"llm.operation": "critic"}) as span:
            response = await (prompt | self.critic_llm).ainvoke(
                {
                    "context": context,
                    "question": state["query"],
                    "generation": state["generation"],
                }
            )
            record_llm_usage(span, response, prompt_text=prompt_text, operation="critic")
        verdict = parse_critic_verdict(str(response.content))
        return {"critic_verdict": verdict}

    def route_after_critic(self, state: GraphState) -> Literal["valid", "retry", "invalid"]:
        verdict = state.get("critic_verdict", {})
        if (
            verdict["groundedness"]
            and verdict["relevance"]
            and not verdict["insufficient_evidence"]
        ):
            return "valid"
        if state.get("loop_count", 0) < self.max_rewrites:
            return "retry"
        return "invalid"

    async def rewrite_node(self, state: GraphState) -> Dict[str, Any]:
        context = "\n\n".join(chunk["content"] for chunk in state.get("reranked_documents", []))
        prompt = PromptTemplate.from_template(
            "Rewrite the search query to retrieve evidence that could address the "
            "original question and resolve the draft's identified evidence gaps. "
            "Use the draft and context to avoid repeating an unhelpful query. "
            "Return only one concise search query.\n\n"
            "Original question: {question}\nDraft answer: {generation}\n"
            "Retrieved context: {context}\n"
            "Unsupported claims: {unsupported_claims}\nRewritten query:"
        )
        verdict = state.get("critic_verdict", {})
        prompt_text = prompt.format(
            question=state["query"],
            generation=state.get("generation", ""),
            context=context,
            unsupported_claims=json.dumps(verdict.get("unsupported_claims", [])),
        )
        with trace_span("llm.rewrite", {"llm.operation": "rewrite"}) as span:
            response = await (prompt | self.generator_llm).ainvoke(
                {
                    "question": state["query"],
                    "generation": state.get("generation", ""),
                    "context": context,
                    "unsupported_claims": json.dumps(verdict.get("unsupported_claims", [])),
                }
            )
            record_llm_usage(span, response, prompt_text=prompt_text, operation="rewrite")
        rewritten_query = str(response.content).strip()
        if not rewritten_query or rewritten_query.casefold() == state["query"].casefold():
            evidence_gap = " ".join(verdict.get("unsupported_claims", []))
            if not evidence_gap:
                evidence_gap = context[:200].strip() or "supporting evidence and details"
            rewritten_query = f"{state['query']} {evidence_gap[:200]}".strip()
        return {
            "sub_queries": [rewritten_query],
            "loop_count": state.get("loop_count", 0) + 1,
        }

    async def reject_node(self, state: GraphState) -> Dict[str, Any]:
        return {
            "generation": (
                "I don't have enough evidence in the indexed documents to answer that reliably."
            ),
            "rejected": True,
        }

    async def check_dependencies(self) -> Dict[str, bool]:
        async def check_pinecone() -> bool:
            return await asyncio.to_thread(self.vector_store.ping)

        async def check_model() -> bool:
            import httpx

            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    response = await client.get(_local_health_url(self.local_model_base_url))
                return response.is_success
            except httpx.HTTPError as error:
                logger.warning(
                    "Local model readiness check failed (%s).",
                    type(error).__name__,
                )
                return False

        async def check_active_corpus() -> bool:
            try:
                active_namespace = self.active_namespace_store.read(self.namespace)
                vector_count = await asyncio.to_thread(
                    self.vector_store.namespace_vector_count, active_namespace
                )
                return bool(vector_count and vector_count > 0)
            except Exception as error:
                logger.warning(
                    "Active corpus readiness check failed (%s).",
                    type(error).__name__,
                )
                return False

        def check_embeddings() -> bool:
            # Lazy embeddings are available if configured; the model itself
            # loads on first use, so readiness does not force the load.
            return getattr(self, "embeddings", None) is not None

        pinecone_ready, model_ready, corpus_ready = await asyncio.gather(
            check_pinecone(), check_model(), check_active_corpus()
        )
        return {
            "pinecone": pinecone_ready,
            "local_model": model_ready,
            "active_corpus": corpus_ready,
            "embeddings": check_embeddings(),
        }

    def build_retrieval_graph(self):
        """Build the retrieval/rerank-only graph used by non-answer workflows."""

        workflow = StateGraph(GraphState)
        workflow.add_node("intent_routing", _trace_node("intent_routing", self.intent_routing_node))
        workflow.add_node("retrieval", _trace_node("retrieval", self.retrieval_node))
        workflow.add_node("rerank", _trace_node("rerank", self.rerank_node))

        workflow.set_entry_point("intent_routing")
        workflow.add_edge("intent_routing", "retrieval")
        workflow.add_edge("retrieval", "rerank")
        workflow.add_edge("rerank", END)
        return workflow.compile()

    def build_graph(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("intent_routing", _trace_node("intent_routing", self.intent_routing_node))
        workflow.add_node("retrieval", _trace_node("retrieval", self.retrieval_node))
        workflow.add_node("rerank", _trace_node("rerank", self.rerank_node))
        workflow.add_node("generator", _trace_node("generator", self.generation_node))
        workflow.add_node("critic", _trace_node("critic", self.critic_node))
        workflow.add_node("rewrite", _trace_node("rewrite", self.rewrite_node))
        workflow.add_node("reject", _trace_node("reject", self.reject_node))

        workflow.set_entry_point("intent_routing")
        workflow.add_edge("intent_routing", "retrieval")
        workflow.add_edge("retrieval", "rerank")
        workflow.add_edge("rerank", "generator")
        workflow.add_edge("generator", "critic")
        workflow.add_conditional_edges(
            "critic",
            self.route_after_critic,
            {"valid": END, "retry": "rewrite", "invalid": "reject"},
        )
        workflow.add_edge("rewrite", "retrieval")
        workflow.add_edge("reject", END)
        return workflow.compile()
