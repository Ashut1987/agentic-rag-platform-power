import asyncio
import json
import logging
import re
import threading
from typing import Any, Dict, List, Literal, Optional, TypedDict
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from ..auth.store import AppDbStore
from ..config import ConfigurationError, PlatformSettings, load_settings
from ..domain.workers import run_worker
from ..observability.tracing import record_llm_usage, set_attributes, trace_span
from ..providers.embeddings import build_embedding_provider
from ..providers.llm import build_openai_compatible_model
from ..providers.vector_store import build_vector_store
from ..retrieval_profiles import load_profile_by_name, select_profile
from ..storage.active_namespace import (
    ActiveNamespaceStore,
    TenantActiveNamespaceStore,
    tenant_namespace,
)
from .graph_workers import VerdictShapeInput, register_graph_workers
from .pipeline import (
    compile_pipeline,
    default_answer_pipeline,
    default_predicates,
    default_retrieval_pipeline,
    make_state_node,
)
from .query_planner import IntentPlanInput, RewriteFallbackInput
from .service import RetrievalService, RetrievedChunk

load_dotenv()
logger = logging.getLogger(__name__)

# Per-graph tenant caches (Milestone 11 #7): bounded FIFO + one lock
# for every graph instance (service/embeddings dicts are per-instance
# attributes; the lock only guards their mutation).
_TENANT_CACHE_LOCK = threading.RLock()
_MAX_TENANT_SERVICES = 32
_MAX_TENANT_EMBEDDINGS = 8


class GraphState(TypedDict, total=False):
    query: str
    document_type: Literal["txt", "pdf", "docx"]
    source: str
    tenant_id: str
    tenant_slug: str
    sub_queries: List[str]
    retrieved_documents: List[RetrievedChunk]
    reranked_documents: List[RetrievedChunk]
    generation: str
    loop_count: int
    critic_verdict: Dict[str, Any]
    critic_malformed: bool
    rejected: bool


def _malformed_verdict() -> Dict[str, Any]:
    return {
        "groundedness": False,
        "relevance": False,
        "insufficient_evidence": True,
        "unsupported_claims": [],
    }


def try_parse_critic_verdict(value: str) -> Optional[Dict[str, Any]]:
    """Parse a critic verdict; None means malformed (vs a legitimate fail)."""
    candidate = value.strip()
    fenced_json = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced_json:
        candidate = fenced_json.group(1).strip()
    try:
        verdict = json.loads(candidate)
    except (TypeError, json.JSONDecodeError):
        return None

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
        return None
    return verdict


def parse_critic_verdict(value: str) -> Dict[str, Any]:
    parsed = try_parse_critic_verdict(value)
    return parsed if parsed is not None else _malformed_verdict()


CRITIC_VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "groundedness": {"type": "boolean"},
        "relevance": {"type": "boolean"},
        "insufficient_evidence": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["groundedness", "relevance", "insufficient_evidence", "unsupported_claims"],
    "additionalProperties": False,
}


def bind_critic_llm(llm: Any) -> Any:
    """Bind a JSON-schema response format where supported; else the plain llm.

    Endpoints without schema support (some local servers) raise on bind or
    on call — callers fall back to the plain prompt path with one retry.
    """
    bind = getattr(llm, "bind", None)
    if not callable(bind):
        return llm
    try:
        return bind(
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "critic_verdict",
                    "strict": True,
                    "schema": CRITIC_VERDICT_SCHEMA,
                },
            }
        )
    except Exception:  # noqa: BLE001 - unsupported binding falls back to plain
        return llm


def _local_health_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parsed.scheme, parsed.netloc, path + "/health", "", ""))


def _trace_node(name: str, fn, graph: Any = None):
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
            if name in {"retrieval", "rerank"}:
                graph_obj = graph or getattr(fn, "__self__", None)
                profile = getattr(graph_obj, "retrieval_profile", None) if graph_obj else None
                if profile is not None:
                    observed["retrieval.profile"] = profile.profile_id
                    observed["chunking.strategy"] = profile.chunking.strategy
                    observed["retrieval.candidate_k"] = profile.retrieval.candidate_k
                    observed["retrieval.final_k"] = profile.retrieval.final_k
            set_attributes(span, observed)
            return result

    return wrapped


class ProductionAgentGraph:
    def __init__(self, settings: Optional[PlatformSettings] = None) -> None:
        self.settings = settings or load_settings()
        if self.settings.vector_store_backend == "pinecone" and not self.settings.pinecone_api_key:
            raise ConfigurationError("PINECONE_API_KEY must be configured.")

        self.index_name = self.settings.index_name
        self.namespace = self.settings.pinecone_namespace
        self.active_namespace_store = ActiveNamespaceStore(self.settings.active_namespace_file)
        self.local_model_base_url = self.settings.local_model_base_url
        self.retrieval_profile = select_profile(self.settings)
        # Lazy: the embedding model downloads/loads on first use, not at startup.
        self.embeddings = build_embedding_provider(self.retrieval_profile)
        self.vector_store = build_vector_store(self.settings)
        self.retrieval_service = RetrievalService(
            vector_store=self.vector_store,
            embeddings=self.embeddings,
            active_namespace_store=self.active_namespace_store,
            namespace=self.namespace,
            profile=self.retrieval_profile,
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
        # Milestone 7 #2: node methods registered as workers; the graph
        # builds its nodes through this registry (substitution seam).
        self.worker_registry = register_graph_workers(self)

    def worst_case_llm_seconds(self) -> float:
        """Return the worst-case LLM time for one retrieve_answer request."""
        rewrite_cycle = (2 * self.llm_timeout_seconds) + self.critic_timeout_seconds
        return (
            self.llm_timeout_seconds
            + self.critic_timeout_seconds
            + (self.max_rewrites * rewrite_cycle)
        )

    async def intent_routing_node(self, state: GraphState) -> Dict[str, Any]:
        spec = self._worker_registry().resolve("intent_plan", "1.0.0")
        planned = await run_worker(spec, IntentPlanInput(query=state["query"]))
        return {"sub_queries": planned.sub_queries, "loop_count": planned.loop_count}

    def _retrieval_service(self) -> RetrievalService:
        service = getattr(self, "retrieval_service", None)
        if service is None:
            service = RetrievalService(
                vector_store=getattr(self, "vector_store", None),
                embeddings=getattr(self, "embeddings", None),
                active_namespace_store=getattr(self, "active_namespace_store", None),
                namespace=getattr(self, "namespace", ""),
                profile=getattr(self, "retrieval_profile", None),
            )
            self.retrieval_service = service
        return service

    def _app_store(self) -> AppDbStore:
        """One AppDbStore per graph, initialized once (Milestone 11 #7).

        Previously every retrieval/rerank invocation constructed a
        store and ran init_db(). Reads on the cached store still hit
        the DB per call, so tenant profile/corpus changes stay live.
        """
        store = getattr(self, "_cached_app_store", None)
        if store is None:
            store = AppDbStore(self.settings.app_db_file)
            store.init_db()
            self._cached_app_store = store
        return store

    def _service_for_state(self, state: GraphState) -> RetrievalService:
        """Resolve the default or per-tenant RetrievalService for this state.

        Tenant routing (M4c): tenant profile from the app DB (fallback:
        deployment default), embeddings cached per profile, namespace
        derived from the tenant slug, active corpus from the DB manifest.
        Caches are locked and FIFO-bounded (Milestone 11 #7); eviction
        only drops the cached object — the next call lazily rebuilds.
        """
        tenant_id = state.get("tenant_id")
        tenant_slug = state.get("tenant_slug")
        if not tenant_id or not tenant_slug:
            return self._retrieval_service()

        with _TENANT_CACHE_LOCK:
            services = getattr(self, "_tenant_services", None)
            if services is None:
                services = {}
                self._tenant_services = services

            app_store = self._app_store()
            profile_name = (
                app_store.get_tenant_profile_name(tenant_id) or self.settings.retrieval_profile
            )
            profile = load_profile_by_name(self.settings, profile_name)
            key = (tenant_id, profile.profile_id)
            if key not in services:
                default_profile = getattr(self, "retrieval_profile", None)
                if default_profile is not None and profile.profile_id == default_profile.profile_id:
                    embeddings = self.embeddings
                else:
                    embeddings_cache = getattr(self, "_tenant_embeddings", None)
                    if embeddings_cache is None:
                        embeddings_cache = {}
                        self._tenant_embeddings = embeddings_cache
                    if profile.profile_id not in embeddings_cache:
                        embeddings_cache[profile.profile_id] = build_embedding_provider(profile)
                        while len(embeddings_cache) > _MAX_TENANT_EMBEDDINGS:
                            embeddings_cache.pop(next(iter(embeddings_cache)))
                    embeddings = embeddings_cache[profile.profile_id]
                services[key] = RetrievalService(
                    vector_store=self.vector_store,
                    embeddings=embeddings,
                    active_namespace_store=TenantActiveNamespaceStore(
                        app_store, tenant_id, profile.profile_id
                    ),
                    namespace=tenant_namespace(self.settings.pinecone_namespace, tenant_slug),
                    profile=profile,
                )
                while len(services) > _MAX_TENANT_SERVICES:
                    services.pop(next(iter(services)))
            return services[key]

    async def retrieval_node(self, state: GraphState) -> Dict[str, Any]:
        chunks = await self._service_for_state(state).retrieve(
            state.get("sub_queries") or [state["query"]],
            document_type=state.get("document_type"),
            source=state.get("source"),
        )
        return {"retrieved_documents": chunks}

    async def rerank_node(self, state: GraphState) -> Dict[str, Any]:
        # Reranking follows the (possibly rewritten) query that produced
        # these candidates, not necessarily the original user query.
        active_query = state["sub_queries"][-1] if state.get("sub_queries") else state["query"]
        ranked = await self._service_for_state(state).rerank(
            active_query, list(state.get("retrieved_documents", []))
        )
        return {"reranked_documents": ranked}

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

    async def _verdict_from(self, raw_text: str) -> Optional[Dict[str, Any]]:
        """Parse a critic verdict through the verdict_shape worker (M9 #3)."""
        spec = self._worker_registry().resolve("verdict_shape", "1.0.0")
        result = await run_worker(spec, VerdictShapeInput(raw_text=raw_text))
        return result.verdict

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
        verdict: Optional[Dict[str, Any]] = None
        with trace_span("llm.critic", {"llm.operation": "critic"}) as span:
            inputs = {
                "context": context,
                "question": state["query"],
                "generation": state["generation"],
            }
            try:
                response = await (prompt | bind_critic_llm(self.critic_llm)).ainvoke(inputs)
                record_llm_usage(span, response, prompt_text=prompt_text, operation="critic")
                verdict = await self._verdict_from(str(response.content))
            except Exception:  # noqa: BLE001 - schema binding unsupported: plain retry below
                verdict = None
            if verdict is None:
                # Bounded retry: one plain-prompt attempt after a malformed
                # or schema-rejected bound response.
                response = await (prompt | self.critic_llm).ainvoke(inputs)
                record_llm_usage(span, response, prompt_text=prompt_text, operation="critic")
                verdict = await self._verdict_from(str(response.content))
        if verdict is None:
            logger.warning("Critic output malformed after retry; answer returned unverified.")
            return {"critic_verdict": _malformed_verdict(), "critic_malformed": True}
        return {"critic_verdict": verdict, "critic_malformed": False}

    def route_after_critic(self, state: GraphState) -> Literal["valid", "retry", "invalid"]:
        if state.get("critic_malformed"):
            # Parse failure after bounded retry is not evidence failure:
            # the (unverified) answer stands rather than a false rejection.
            return "valid"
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
        spec = self._worker_registry().resolve("rewrite_fallback", "1.0.0")
        planned = await run_worker(
            spec,
            RewriteFallbackInput(
                query=state["query"],
                rewritten=str(response.content),
                unsupported_claims=list(verdict.get("unsupported_claims", [])),
                context=context,
            ),
        )
        rewritten_query = planned.rewritten_query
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

    def _worker_registry(self):
        registry = getattr(self, "worker_registry", None)
        if registry is None:
            registry = register_graph_workers(self)
            self.worker_registry = registry
        return registry

    def _node_fn(self, name: str):
        """Resolve a node through the worker registry (Milestone 7 #2/#3).

        The spec is resolved at build time, so `worker_registry.replace`
        before building substitutes the node's handler — the seam tests
        and pipelines use. Execution semantics (DTO round-trip,
        partial-update merge) are identical to calling the method.
        """
        spec = self._worker_registry().resolve(name, "1.0.0")
        return make_state_node(spec)

    def _compile_default(self, spec) -> Any:
        return compile_pipeline(
            spec,
            self._worker_registry(),
            default_predicates(self),
            state_schema=GraphState,
            node_wrapper=lambda name, fn: _trace_node(name, fn, self),
        )

    def build_retrieval_graph(self):
        """Compiled default retrieval-only graph (non-answer workflows)."""
        return self._compile_default(default_retrieval_pipeline())

    def build_graph(self):
        """Compiled default answer graph (Milestone 7 #3)."""
        return self._compile_default(default_answer_pipeline())
