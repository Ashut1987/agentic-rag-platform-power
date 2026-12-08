import asyncio
import json
import logging
import os
import re
from collections.abc import Mapping
from typing import Any, Dict, List, Literal, TypedDict
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from pinecone import Pinecone

from ..observability.tracing import record_llm_usage, set_attributes, trace_span
from ..storage.active_namespace import ActiveNamespaceStore
from .embeddings import LazyHuggingFaceEmbeddings

load_dotenv()
logger = logging.getLogger(__name__)


class ConfigurationError(RuntimeError):
    pass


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
    def __init__(self) -> None:
        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        if not pinecone_api_key:
            raise ConfigurationError("PINECONE_API_KEY must be configured.")

        self.index_name = os.getenv("INDEX_NAME", "agentic-rag-poc")
        self.namespace = os.getenv("PINECONE_NAMESPACE", "portfolio-documents")
        self.active_namespace_store = ActiveNamespaceStore(
            os.getenv("ACTIVE_NAMESPACE_FILE", ".state/active_namespace.json")
        )
        self.local_model_base_url = os.getenv(
            "LOCAL_MODEL_BASE_URL", "http://127.0.0.1:11435/v1"
        ).rstrip("/")
        # Lazy: the model downloads/loads on first embed call, not at startup.
        self.embeddings = LazyHuggingFaceEmbeddings(
            model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        )
        self.pinecone = Pinecone(api_key=pinecone_api_key)
        self.index = self.pinecone.Index(self.index_name)
        self.llm_timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
        self.critic_timeout_seconds = float(os.getenv("CRITIC_TIMEOUT_SECONDS", "15"))
        self.max_rewrites = int(os.getenv("MAX_QUERY_REWRITES", "1"))
        self.generator_llm = ChatOpenAI(
            base_url=self.local_model_base_url,
            api_key=os.getenv("LOCAL_MODEL_API_KEY", "local-token-bypass"),
            model=os.getenv("GENERATOR_MODEL", "local-model"),
            temperature=0.3,
            timeout=self.llm_timeout_seconds,
        )
        self.critic_llm = ChatOpenAI(
            base_url=self.local_model_base_url,
            api_key=os.getenv("LOCAL_MODEL_API_KEY", "local-token-bypass"),
            model=os.getenv("CRITIC_MODEL", "local-model"),
            temperature=0.0,
            timeout=self.critic_timeout_seconds,
        )

    def worst_case_llm_seconds(self) -> float:
        """Return the worst-case LLM time for one retrieve_answer request.

        A rewrite cycle performs a rewrite generation, a new answer generation,
        and a critic review. The initial cycle performs one answer generation
        and one critic review.
        """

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
            query_options = {
                "vector": query_vector,
                "top_k": 8,
                "include_metadata": True,
                "namespace": active_namespace,
            }
            metadata_filter = {}
            if state.get("document_type"):
                metadata_filter["document_type"] = {"$eq": state["document_type"]}
            if state.get("source"):
                metadata_filter["source"] = {"$eq": state["source"]}
            if metadata_filter:
                query_options["filter"] = metadata_filter
            response = await asyncio.to_thread(self.index.query, **query_options)
            for match in response.get("matches", []):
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
        # Lexical reranking must follow the (possibly rewritten) query that
        # produced these candidates, not the original user query.
        active_query = state["sub_queries"][-1] if state.get("sub_queries") else state["query"]
        query_terms = set(re.findall(r"\w+", active_query.lower()))
        ranked_chunks = []
        for chunk in state.get("retrieved_documents", []):
            content_terms = set(re.findall(r"\w+", chunk["content"].lower()))
            lexical_overlap = len(query_terms & content_terms) / max(len(query_terms), 1)
            ranked_chunks.append({**chunk, "score": chunk["score"] + 0.25 * lexical_overlap})
        ranked_chunks.sort(key=lambda chunk: chunk["score"], reverse=True)
        return {"reranked_documents": ranked_chunks[:5]}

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
            try:
                await asyncio.to_thread(self.index.describe_index_stats)
                return True
            except Exception as error:
                logger.warning("Pinecone readiness check failed (%s).", type(error).__name__)
                return False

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
                stats = await asyncio.to_thread(self.index.describe_index_stats)
                namespaces = (
                    stats.get("namespaces")
                    if isinstance(stats, Mapping)
                    else getattr(stats, "namespaces", None)
                )
                if not isinstance(namespaces, Mapping):
                    return False
                namespace_stats = namespaces.get(active_namespace)
                if namespace_stats is None:
                    return False
                vector_count = (
                    namespace_stats.get("vector_count")
                    if isinstance(namespace_stats, Mapping)
                    else getattr(namespace_stats, "vector_count", 0)
                )
                return (
                    isinstance(vector_count, int)
                    and not isinstance(vector_count, bool)
                    and vector_count > 0
                )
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
