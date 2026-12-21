import asyncio
import contextvars
import hashlib
import hmac
import logging
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, closing, suppress
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .application.agent_creation import (
    CreationInput,
    enabled_sources_for_tenant,
    register_creation_agent,
    validate_agent_draft,
)
from .application.agent_publishing import AgentLifecycleService, AgentPublicationError
from .application.agent_sandbox import _REFUSAL_PHRASES, SandboxRunner
from .application.agents import AgentCompileError, get_compiled_agent_registry
from .application.workers import execute_worker
from .application.workflows import TaskExecutionError, build_task_registry
from .auth.rate_limit import PostgresRateLimiter, RateLimiter, SqliteRateLimiter
from .auth.service import AuthService, Principal
from .auth.store import AppDbStore
from .config import load_settings
from .domain.agents import AgentSpecError, AgentStatus
from .domain.tasks import (
    SourceCitation,
    TaskRequest,
    TaskResponse,
)
from .observability.tracing import (
    _llm_usage_var,
    get_llm_usage,
    init_tracing,
    reset_llm_usage,
    trace_span,
)
from .retrieval.graph import ProductionAgentGraph
from .storage.agents import AgentRegistryStore
from .storage.jobs import JobRecord, JobStore
from .storage.request_metrics import (
    check_tenant_token_budget,
    initialize_metrics_store,
    prune_metrics,
    read_dashboard_metrics,
    record_rating,
    record_request,
)

logger = logging.getLogger(__name__)

# --- Correlation IDs in logs (L8) -------------------------------------------
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or "-"
        return True


def _configure_request_id_logging() -> None:
    """Attach RequestIdFilter at lifespan startup (Milestone 11 #9).

    Root handlers are filtered so loggers created after startup also
    carry request_id (their records propagate through root handlers);
    existing loggers are attached too. Replaces the import-time
    mutation, which missed later-created loggers.
    """

    def _ensure(target) -> None:
        if not any(isinstance(existing, RequestIdFilter) for existing in target.filters):
            target.addFilter(RequestIdFilter())

    for handler in list(logging.getLogger().handlers):
        _ensure(handler)
    for candidate in list(logging.Logger.manager.loggerDict.values()):
        if isinstance(candidate, logging.Logger):
            _ensure(candidate)


async def _prune_loop() -> None:
    interval = load_settings().telemetry_prune_interval_seconds
    if interval <= 0:
        return
    while True:
        await asyncio.sleep(interval)
        try:
            await run_in_threadpool(prune_metrics)
        except Exception as error:  # keep the loop alive on transient failures
            logger.warning("Scheduled telemetry prune failed (%s).", type(error).__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    initialize_metrics_store()
    init_tracing()
    graph = ProductionAgentGraph()
    application.state.agent_executor = graph.build_graph()
    application.state.retrieval_executor = graph.build_retrieval_graph()
    application.state.agent_system = graph
    application.state.task_registry = build_task_registry(
        graph,
        application.state.agent_executor,
        application.state.retrieval_executor,
    )
    settings = load_settings()
    application.state.settings = settings
    application.state.auth_service = (
        AuthService(settings) if settings.auth_mode != "disabled" else None
    )
    application.state.job_store = JobStore(settings.app_db_file)
    application.state.job_store.init_db()
    request_timeout = settings.request_timeout_seconds
    worst_case = graph.worst_case_llm_seconds()
    if request_timeout < worst_case:
        logger.warning(
            "REQUEST_TIMEOUT_SECONDS=%.0fs is below the retrieval worst case of %.0fs.",
            request_timeout,
            worst_case,
        )
    application.state.request_timeout = request_timeout
    # (AuthService/JobStore singletons initialized above.)
    if not settings.monitoring_api_key:
        logger.warning(
            "MONITORING_API_KEY is not set; monitoring endpoints are unauthenticated "
            "(acceptable only for loopback-local development)."
        )
    _configure_request_id_logging()
    prune_task = asyncio.create_task(_prune_loop())
    try:
        yield
    finally:
        prune_task.cancel()
        with suppress(asyncio.CancelledError):
            await prune_task


def _package_version() -> str:
    """Single version source (Milestone 11 #10): installed distribution
    metadata, falling back to pyproject.toml when running uninstalled
    from a source tree. No hardcoded API version string to drift."""
    try:
        return metadata.version("agentic-rag-platform")
    except metadata.PackageNotFoundError:
        pass
    try:
        import tomllib

        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        return str(tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"])
    except Exception:  # noqa: BLE001 - version display must never break startup
        return "0.0.0+unknown"


app = FastAPI(
    title="Agentic RAG Core Gateway API",
    description="API for the local Agentic RAG document assistant.",
    version=_package_version(),
    lifespan=lifespan,
)

allowed_origins = load_settings().cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Tenant-Id"],
)

TRACKED_ROUTES = {"/api/v1/query", "/api/v1/tasks"}


def _query_hash(text: str) -> str:
    """Stable fingerprint of a normalized question (never store raw text)."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


async def _record_request_safely(*args, **kwargs) -> None:
    try:
        await run_in_threadpool(record_request, *args, **kwargs)
    except Exception as error:
        logger.warning(
            "Request metrics could not be recorded (%s).",
            type(error).__name__,
        )


@app.middleware("http")
async def collect_request_metrics(request: Request, call_next):
    route = request.url.path
    request_id = uuid4().hex
    request.state.request_id = request_id
    token = request_id_var.set(request_id)
    usage_token = None
    try:
        if route not in TRACKED_ROUTES:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response

        usage_token = reset_llm_usage()
        started_at = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            await _record_request_safely(
                request_id,
                request.method,
                route,
                500,
                (time.perf_counter() - started_at) * 1000,
                getattr(request.state, "retrieved_chunk_count", None),
                getattr(request.state, "citation_count", None),
                getattr(request.state, "critic_passed", None),
                getattr(request.state, "task_type", None),
                tenant_id=getattr(getattr(request.state, "principal", None), "tenant_id", None),
                query_hash=getattr(request.state, "query_hash", None),
                tokens_in=get_llm_usage()["input_tokens"] or None,
                tokens_out=get_llm_usage()["output_tokens"] or None,
            )
            raise

        await _record_request_safely(
            request_id,
            request.method,
            route,
            response.status_code,
            (time.perf_counter() - started_at) * 1000,
            getattr(request.state, "retrieved_chunk_count", None),
            getattr(request.state, "citation_count", None),
            getattr(request.state, "critic_passed", None),
            getattr(request.state, "task_type", None),
            tenant_id=getattr(getattr(request.state, "principal", None), "tenant_id", None),
            query_hash=getattr(request.state, "query_hash", None),
            tokens_in=get_llm_usage()["input_tokens"] or None,
            tokens_out=get_llm_usage()["output_tokens"] or None,
        )
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        if usage_token is not None:
            _llm_usage_var.reset(usage_token)
        request_id_var.reset(token)


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    document_type: Optional[Literal["txt", "pdf", "docx"]] = None
    source: Optional[str] = Field(default=None, max_length=512)

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Query text cannot be blank.")
        return normalized

    @field_validator("source")
    @classmethod
    def normalize_source(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("Source filter cannot be blank.")
        return normalized


class QueryResponse(BaseModel):
    query: str
    generation: str
    sub_queries: List[str]
    retrieved_documents: List[str]
    sources: List[SourceCitation]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    rating: Literal["up", "down"]


# --- Authentication (Milestone 4) -------------------------------------------


def get_principal(request: Request) -> Principal:
    app_state = getattr(getattr(request, "app", None), "state", None)
    settings = getattr(app_state, "settings", None) or load_settings()
    if settings.auth_mode == "disabled":
        principal = Principal.anonymous()
        state = getattr(request, "state", None)
        if state is not None:
            state.principal = principal
        return principal
    service = getattr(app_state, "auth_service", None) or AuthService(settings)
    try:
        principal = service.resolve_principal(
            request.headers, tenant_header=request.headers.get("X-Tenant-Id")
        )
    except PermissionError as error:
        raise HTTPException(status_code=403, detail="Forbidden.") from error
    except ValueError as error:
        raise HTTPException(status_code=401, detail="Authentication required.") from error
    state = getattr(request, "state", None)
    if state is not None:
        state.principal = principal
    return principal


_rate_limiter = RateLimiter()
_sqlite_limiters: dict = {}
# Limiter cache guard (Milestone 11 #7): locked + FIFO-bounded; keys are
# per app-DB file / Postgres DSN and tiny in practice. Eviction drops
# the limiter object; the next acquire lazily recreates it.
_LIMITER_CACHE_LOCK = threading.Lock()
_MAX_LIMITER_CACHE_ENTRIES = 16


def _get_limiter(settings) -> object:
    store = getattr(settings, "rate_limit_store", "memory")
    if store == "sqlite":
        key = str(settings.app_db_file)
        factory = lambda: SqliteRateLimiter(settings.app_db_file)  # noqa: E731
    elif store == "postgres":
        key = f"postgres:{settings.postgres_dsn}"
        factory = lambda: PostgresRateLimiter(settings.postgres_dsn)  # noqa: E731
    else:
        return _rate_limiter
    with _LIMITER_CACHE_LOCK:
        if key not in _sqlite_limiters:
            _sqlite_limiters[key] = factory()
            while len(_sqlite_limiters) > _MAX_LIMITER_CACHE_ENTRIES:
                _sqlite_limiters.pop(next(iter(_sqlite_limiters)))
        return _sqlite_limiters[key]


def require_scopes(*scopes: str):
    """AND semantics: the principal must hold *all* required scopes (or `*`)."""

    def dep(
        principal: Principal = Depends(get_principal),
        request: Request = None,  # type: ignore[assignment]
    ) -> Principal:
        if "*" in principal.scopes or set(scopes).issubset(principal.scopes):
            settings = load_settings()
            limit = settings.rate_limit_requests_per_minute
            if limit > 0 and request is not None:
                identity = principal.tenant_id or principal.user_id or "anonymous"
                if not _get_limiter(settings).allow(f"{identity}:{request.url.path}", limit):
                    raise HTTPException(status_code=429, detail="Rate limit exceeded.")
            return principal
        raise HTTPException(status_code=403, detail="Insufficient scopes.")

    return dep


def _enforce_token_budget(principal: Principal) -> None:
    """Soft per-tenant daily token cap (Milestone 6 #5b).

    Blocks new work only when *reported* usage today has reached the
    cap; disabled cap (0) or unmeasured-only usage never blocks.
    """
    settings = load_settings()
    cap = getattr(settings, "tenant_daily_token_cap", 0)
    if cap <= 0 or not principal.tenant_id:
        return
    budget = check_tenant_token_budget(principal.tenant_id, cap, settings.telemetry_db_file)
    if not budget["allowed"]:
        raise HTTPException(
            status_code=429,
            detail="Daily token budget exceeded for this tenant.",
        )


def _require_tenant(principal: Principal) -> None:
    """Tenant-scoped endpoints need a resolved tenant in auth-enabled modes."""
    if load_settings().auth_mode == "disabled":
        return
    if not principal.tenant_id:
        raise HTTPException(
            status_code=403,
            detail="Tenant selection required (X-Tenant-Id header or single-membership account).",
        )


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=200)


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str = Field(min_length=1, max_length=500)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user_id: str


class MeResponse(BaseModel):
    user_id: Optional[str]
    email: Optional[str]
    tenant_id: Optional[str]
    tenant_slug: Optional[str]
    roles: List[str]
    scopes: List[str]
    auth_type: str


def _auth_service_or_503() -> AuthService:
    settings = load_settings()
    if settings.auth_mode == "disabled":
        raise HTTPException(status_code=503, detail="Authentication is disabled.")
    return AuthService(settings)


def _client_ip(request, settings) -> str:
    """Client identity for throttling (Milestone 11 #9).

    Socket peer by default; X-Forwarded-For (first hop) only when
    AUTH_TRUST_PROXY_HEADERS is set for a documented proxy deployment
    whose proxy overwrites the header.
    """
    if getattr(settings, "auth_trust_proxy_headers", False) and request is not None:
        forwarded = request.headers.get("x-forwarded-for") if request.headers else None
        if forwarded:
            return forwarded.split(",")[0].strip()
    client = getattr(request, "client", None) if request is not None else None
    return client.host if client is not None else "unknown"


@app.post("/auth/login", response_model=TokenResponse)
def login(payload: LoginRequest, request: Request = None):  # type: ignore[assignment]
    settings = load_settings()
    limit = settings.rate_limit_requests_per_minute
    if limit > 0:
        limiter = _get_limiter(settings)
        # Per-IP first (credential stuffing rotates emails from one IP),
        # then the pre-existing per-email lockout — both on the same
        # limiter store, same cap.
        if not limiter.allow(f"login-ip:{_client_ip(request, settings)}", min(limit, 10)):
            raise HTTPException(status_code=429, detail="Too many login attempts.")
        if not limiter.allow(f"login:{payload.email.lower()}", min(limit, 10)):
            raise HTTPException(status_code=429, detail="Too many login attempts.")
    try:
        return _auth_service_or_503().authenticate_password(payload.email, payload.password)
    except ValueError as error:
        raise HTTPException(status_code=401, detail="Invalid email or password.") from error


@app.post("/auth/refresh", response_model=TokenResponse)
def refresh(payload: RefreshRequest):
    try:
        return _auth_service_or_503().refresh(payload.refresh_token)
    except ValueError as error:
        raise HTTPException(status_code=401, detail="Invalid refresh token.") from error


@app.post("/auth/logout")
def logout(payload: RefreshRequest):
    _auth_service_or_503().logout(payload.refresh_token)
    return {"status": "revoked"}


@app.get("/auth/me", response_model=MeResponse)
def me(principal: Principal = Depends(get_principal)):
    return MeResponse(
        user_id=principal.user_id,
        email=principal.email,
        tenant_id=principal.tenant_id,
        tenant_slug=principal.tenant_slug,
        roles=principal.roles,
        scopes=sorted(principal.scopes),
        auth_type=principal.auth_type,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def readiness(request: Request):
    dependencies = await request.app.state.agent_system.check_dependencies()
    is_ready = all(dependencies.values())
    if not is_ready:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "dependencies": dependencies},
        )
    return {"status": "ready", "dependencies": dependencies}


@app.post("/api/v1/query", response_model=QueryResponse)
async def query_agent_endpoint(
    request: QueryRequest,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("tasks:create")),
):
    _require_tenant(_principal)
    _enforce_token_budget(_principal)
    http_request.state.query_hash = _query_hash(request.query)
    try:
        with trace_span(
            "query.execute",
            {
                "request.id": getattr(http_request.state, "request_id", None),
                "http.route": "/api/v1/query",
            },
        ):
            final_state = await asyncio.wait_for(
                http_request.app.state.agent_executor.ainvoke(
                    {
                        "query": request.query,
                        "document_type": request.document_type,
                        "source": request.source,
                        "loop_count": 0,
                        **(
                            {
                                "tenant_id": _principal.tenant_id,
                                "tenant_slug": _principal.tenant_slug,
                            }
                            if _principal.tenant_id
                            else {}
                        ),
                    }
                ),
                timeout=http_request.app.state.request_timeout,
            )
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504, detail="The request exceeded the processing time limit."
        )
    except Exception as error:
        logger.error("Agent request failed (%s).", type(error).__name__)
        raise HTTPException(status_code=500, detail="The request could not be processed.")

    http_request.state.retrieved_chunk_count = len(final_state.get("reranked_documents", []))
    http_request.state.critic_passed = (
        None if final_state.get("critic_malformed") else not bool(final_state.get("rejected"))
    )
    chunks = [] if final_state.get("rejected") else final_state.get("reranked_documents", [])
    sources = []
    seen_sources = set()
    for chunk in chunks:
        source_id = chunk["id"]
        if source_id in seen_sources:
            continue
        seen_sources.add(source_id)
        sources.append(
            SourceCitation(
                chunk_id=chunk["id"],
                document_id=chunk["doc_id"],
                document_version=chunk["doc_version"],
                source=chunk["source"],
                title=chunk["title"],
                document_type=chunk["document_type"],
                date=chunk["date"],
                section=chunk["section"],
                chunk_index=chunk["chunk_index"],
            )
        )

    http_request.state.citation_count = len(sources)
    return QueryResponse(
        query=final_state["query"],
        generation=final_state["generation"],
        sub_queries=final_state.get("sub_queries", []),
        retrieved_documents=[chunk["content"] for chunk in chunks],
        sources=sources,
    )


def require_monitoring_key(request: Request) -> None:
    """Gate monitoring endpoints.

    Auth-enabled modes: a principal with the ``monitor:read`` scope or an
    owner/admin role. Disabled mode preserves the legacy shared
    MONITORING_API_KEY behaviour (M10).
    """
    settings = load_settings()
    if settings.auth_mode != "disabled":
        principal = get_principal(request)
        if (
            "*" in principal.scopes
            or "monitor:read" in principal.scopes
            or {"owner", "admin"} & set(principal.roles)
        ):
            return
        raise HTTPException(status_code=403, detail="Monitoring scope required.")
    expected = settings.monitoring_api_key
    if not expected:
        return
    provided = request.headers.get("X-API-Key", "")
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Monitoring API key required.")


def _principal_tenant_id(http_request: Request) -> Optional[str]:
    if load_settings().auth_mode == "disabled":
        return None
    principal = getattr(http_request.state, "principal", None)
    return principal.tenant_id if principal is not None else None


@app.get("/api/v1/monitoring/summary", dependencies=[Depends(require_monitoring_key)])
def monitoring_summary(http_request: Request, days: int = Query(default=7, ge=1, le=90)):
    return read_dashboard_metrics(days=days, tenant_id=_principal_tenant_id(http_request))


@app.post("/api/v1/monitoring/ratings", dependencies=[Depends(require_monitoring_key)])
def submit_feedback(request: FeedbackRequest, http_request: Request):
    if not record_rating(
        request.request_id,
        request.rating,
        tenant_id=_principal_tenant_id(http_request),
    ):
        raise HTTPException(status_code=404, detail="Query request was not found.")
    return {"status": "saved"}


# --- Governed Agent Studio (Milestone 12 #7) --------------------------------
# Control-plane routes over the #1 registry, #4_creation/validator, #5
# sandbox, and #6 lifecycle service. Runtime execution stays on the
# existing dispatcher/JobWorker (published agents run as ordinary
# agent_invoke tasks); no route here executes client work directly
# except sandbox evaluation, which runs in the isolated sandbox
# registry via SandboxRunner.


class AgentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4000)
    template_id: Optional[str] = Field(default=None, pattern=r"^[a-z][a-z0-9_-]{0,79}$")


class AgentDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec: Dict[str, Any]


class AgentRollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    to_version: Optional[str] = Field(default=None, pattern=r"^\d+\.\d+\.\d+$")


def _studio_stores(http_request: Request):
    settings = getattr(http_request.app.state, "settings", None) or load_settings()
    app_store = getattr(http_request.app.state, "studio_app_store", None)
    if app_store is None:
        auth_service = getattr(http_request.app.state, "auth_service", None)
        app_store = (
            auth_service.store if auth_service is not None else AppDbStore(settings.app_db_file)
        )
        http_request.app.state.studio_app_store = app_store
    agent_store = getattr(http_request.app.state, "agent_store", None)
    if agent_store is None:
        agent_store = AgentRegistryStore(settings.app_db_file, audit_store=app_store)
        agent_store.init_db()
        http_request.app.state.agent_store = agent_store
    # Bind agent_invoke dispatch on this process's task registry so
    # invocation resolves (and lazily hydrates) even before the first
    # in-process publish.
    task_registry = getattr(http_request.app.state, "task_registry", None)
    if task_registry is not None:
        get_compiled_agent_registry(store=agent_store).ensure_dispatch(task_registry)
    return settings, app_store, agent_store


def _studio_tenant(http_request: Request, principal: Principal, app_store, settings) -> Principal:
    """Effective studio principal: verified tenant in auth modes; in the
    disabled demo profile, resolve via X-Tenant-Id slug or the single
    provisioned tenant (anonymous-operator posture, as elsewhere)."""
    if principal.tenant_id:
        return principal
    if settings.auth_mode != "disabled":
        _require_tenant(principal)  # raises the standard 403
        return principal  # pragma: no cover - _require_tenant always raises here
    slug = http_request.headers.get("X-Tenant-Id")
    tenant = app_store.get_tenant_by_slug(slug) if slug else None
    if tenant is None and not slug:
        tenants = app_store.list_tenants()
        if len(tenants) == 1:
            tenant = tenants[0]
    if tenant is None:
        raise HTTPException(
            status_code=400,
            detail="Tenant selection required (X-Tenant-Id header or single-tenant deployment).",
        )
    return Principal(
        user_id=None,
        email=None,
        tenant_id=tenant.id,
        tenant_slug=tenant.slug,
        roles=["owner"],
        scopes={"*"},
        auth_type="demo",
    )


def _lifecycle_service(http_request: Request, agent_store, app_store) -> AgentLifecycleService:
    return AgentLifecycleService(
        agent_store,
        workflow_registry=getattr(http_request.app.state, "task_registry", None),
        compiled_registry=get_compiled_agent_registry(store=agent_store),
        app_store=app_store,
    )


def _sandbox_runner(http_request: Request, agent_store) -> SandboxRunner:
    # The runner owns a persistent compiled registry bound into the
    # sandbox workflow registry's dispatch; it must be reused across
    # requests (a fresh runner would strand the bound dispatch).
    runner = getattr(http_request.app.state, "sandbox_runner", None)
    if runner is None:
        registry = getattr(http_request.app.state, "sandbox_registry", None)
        if registry is None:
            registry = build_task_registry(
                http_request.app.state.agent_system,
                http_request.app.state.agent_executor,
                http_request.app.state.retrieval_executor,
            )
            http_request.app.state.sandbox_registry = registry
        runner = SandboxRunner(registry, store=agent_store)
        http_request.app.state.sandbox_runner = runner
    return runner


def _creation_registry(http_request: Request):
    registry = getattr(http_request.app.state, "creation_registry", None)
    if registry is None:
        registry = register_creation_agent(http_request.app.state.agent_system.generator_llm)
        http_request.app.state.creation_registry = registry
    return registry


def _agent_record_or_404(agent_store, tenant_id: str, name: str, version: str):
    record = agent_store.get_version(tenant_id, name, version)
    if record is None:
        raise HTTPException(status_code=404, detail="Agent not found.")
    return record


def _can_read(principal: Principal, record, current: Optional[str]) -> bool:
    if "*" in principal.scopes or "agents:create" in principal.scopes:
        return True
    # Reader-equivalent principals see only the current published version.
    return record.status == AgentStatus.PUBLISHED and current == record.version


def _version_summary(record, current: Optional[str]) -> dict:
    return {
        "name": record.name,
        "version": record.version,
        "status": record.status.value,
        "checksum": record.checksum,
        "template_id": record.spec.template_id,
        "created_by": record.created_by,
        "is_current": current == record.version,
    }


def _spec_payload(record, current: Optional[str]) -> dict:
    return {**_version_summary(record, current), "spec": record.spec.model_dump(mode="json")}


def _transition_or_409(agent_store, tenant_id, name, version, target, actor_id):
    try:
        return agent_store.transition(tenant_id, name, version, target, actor=actor_id)
    except AgentSpecError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def _issue_dicts(issues) -> list:
    out = []
    for issue in issues or []:
        out.append(issue.model_dump() if hasattr(issue, "model_dump") else {"reason": str(issue)})
    return out


def _publication_error(response_error: AgentPublicationError) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail={
            "message": str(response_error),
            "issues": _issue_dicts(response_error.issues),
        },
    )


@app.post("/api/v1/agents")
async def studio_create_agent_from_text(
    payload: AgentCreateRequest,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:create")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    enabled = sorted(enabled_sources_for_tenant(app_store, principal.tenant_id))
    try:
        output = await execute_worker(
            _creation_registry(http_request),
            "agent_creation",
            CreationInput(
                text=payload.text,
                template_id=payload.template_id,
                tenant_id=principal.tenant_id or "",
                enabled_sources=enabled,
            ),
        )
    except TaskExecutionError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    if output.status == "clarifying_questions":
        return {"status": "clarifying_questions", "questions": output.questions}
    if output.status != "draft" or output.spec is None:
        raise HTTPException(
            status_code=422,
            detail={"message": "Creation rejected.", "issues": _issue_dicts(output.issues)},
        )
    try:
        record = agent_store.create_version(
            principal.tenant_id or "", output.spec, created_by=principal.user_id
        )
    except AgentSpecError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    current = agent_store.get_current_version(principal.tenant_id or "", output.spec.name)
    return JSONResponse(
        status_code=201, content={"status": "draft", **_spec_payload(record, current)}
    )


@app.post("/api/v1/agents/drafts")
def studio_create_agent_draft(
    payload: AgentDraftRequest,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:create")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    result = validate_agent_draft(
        payload.spec,
        tenant_id=principal.tenant_id or "",
        enabled_sources=enabled_sources_for_tenant(app_store, principal.tenant_id or ""),
    )
    if not result.ok or result.spec is None:
        raise HTTPException(
            status_code=422,
            detail={"message": "Draft validation failed.", "issues": _issue_dicts(result.issues)},
        )
    try:
        record = agent_store.create_version(
            principal.tenant_id or "", result.spec, created_by=principal.user_id
        )
    except AgentSpecError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    current = agent_store.get_current_version(principal.tenant_id or "", result.spec.name)
    return JSONResponse(
        status_code=201, content={"status": "draft", **_spec_payload(record, current)}
    )


@app.get("/api/v1/agents")
def studio_list_agents(
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:read")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    agents = []
    for name in agent_store.list_agents(tenant_id):
        current = agent_store.get_current_version(tenant_id, name)
        versions = [
            _version_summary(record, current)
            for record in agent_store.list_versions(tenant_id, name)
            if _can_read(principal, record, current)
        ]
        if versions:
            agents.append({"name": name, "current_version": current, "versions": versions})
    return {"tenant_id": tenant_id, "agents": agents}


@app.get("/api/v1/agents/{name}")
def studio_get_agent(
    name: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:read")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    current = agent_store.get_current_version(tenant_id, name)
    records = agent_store.list_versions(tenant_id, name)
    visible = [r for r in records if _can_read(principal, r, current)]
    if not visible:
        raise HTTPException(status_code=404, detail="Agent not found.")
    return {
        "name": name,
        "current_version": current,
        "versions": [_version_summary(r, current) for r in visible],
    }


@app.get("/api/v1/agents/{name}/usage")
def studio_agent_usage(
    name: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("monitor:read")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    if name not in agent_store.list_agents(tenant_id):
        raise HTTPException(status_code=404, detail="Agent not found.")
    metrics: Dict[str, Dict[str, Any]] = {}
    try:
        with closing(sqlite3.connect(settings.telemetry_db_file)) as conn:
            conn.row_factory = sqlite3.Row
            for row in conn.execute(
                "SELECT request_id, tokens_in, tokens_out, latency_ms, critic_passed"
                " FROM request_metrics WHERE tenant_id = ?",
                (tenant_id,),
            ):
                metrics[row["request_id"]] = dict(row)
    except sqlite3.Error:
        metrics = {}
    versions: Dict[str, Dict[str, Any]] = {}

    def _blank() -> Dict[str, Any]:
        return {
            "calls": 0,
            "succeeded": 0,
            "failed": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_ms_total": 0.0,
            "refusals": 0,
            "verifier_failures": 0,
        }

    for job in _job_store(http_request).list_jobs(tenant_id=tenant_id, limit=1000):
        if job.task_type != "agent_invoke":
            continue
        payload = job.payload or {}
        if payload.get("agent_name") != name:
            continue
        agg = versions.setdefault(str(payload.get("agent_version")), _blank())
        agg["calls"] += 1
        if job.status == "succeeded":
            agg["succeeded"] += 1
        else:
            agg["failed"] += 1
        metric = metrics.get(job.id) or {}
        agg["tokens_in"] += int(metric.get("tokens_in") or 0)
        agg["tokens_out"] += int(metric.get("tokens_out") or 0)
        agg["latency_ms_total"] += float(metric.get("latency_ms") or 0.0)
        result = job.result or {}
        if result.get("critic_passed") is False:
            agg["verifier_failures"] += 1
        value = (result.get("result") or {}).get("value") or {}
        text_parts = [
            str(value.get("answer") or ""),
            str(value.get("summary") or ""),
            " ".join(str(v) for v in (value.get("values") or {}).values() if v),
        ]
        text = " ".join(text_parts).lower()
        extract_values = value.get("values") or {}
        if any(phrase in text for phrase in _REFUSAL_PHRASES) or (
            extract_values and all(not v for v in extract_values.values())
        ):
            agg["refusals"] += 1
    totals = _blank()
    for agg in versions.values():
        agg["average_latency_ms"] = (
            round(agg["latency_ms_total"] / agg["calls"], 3) if agg["calls"] else 0.0
        )
        for key in totals:
            totals[key] += agg[key]
    if totals["calls"]:
        totals["average_latency_ms"] = round(totals["latency_ms_total"] / totals["calls"], 3)
    else:
        totals["average_latency_ms"] = 0.0
    return {"agent": name, "tenant_id": tenant_id, "versions": versions, "totals": totals}


@app.get("/api/v1/agents/{name}/{version}")
def studio_get_agent_version(
    name: str,
    version: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:read")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    record = _agent_record_or_404(agent_store, tenant_id, name, version)
    current = agent_store.get_current_version(tenant_id, name)
    if not _can_read(principal, record, current):
        raise HTTPException(status_code=404, detail="Agent not found.")
    return _spec_payload(record, current)


@app.post("/api/v1/agents/{name}/{version}/validate")
def studio_validate_agent(
    name: str,
    version: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:create")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    record = _agent_record_or_404(agent_store, tenant_id, name, version)
    if record.status not in (AgentStatus.DRAFT, AgentStatus.VALIDATING):
        raise HTTPException(status_code=409, detail="Only draft versions can be validated.")
    raw = record.spec.model_dump(mode="json")
    raw.pop("checksum", None)
    raw["status"] = "draft"
    result = validate_agent_draft(
        raw,
        tenant_id=tenant_id,
        enabled_sources=enabled_sources_for_tenant(app_store, tenant_id),
    )
    if not result.ok:
        return {"valid": False, "issues": _issue_dicts(result.issues)}
    if record.status == AgentStatus.DRAFT:
        record = _transition_or_409(
            agent_store, tenant_id, name, version, AgentStatus.VALIDATING, principal.user_id
        )
    return {"valid": True, "status": record.status.value}


@app.post("/api/v1/agents/{name}/{version}/sandbox")
async def studio_run_sandbox(
    name: str,
    version: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:test")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    record = _agent_record_or_404(agent_store, tenant_id, name, version)
    if record.status == AgentStatus.VALIDATING:
        record = _transition_or_409(
            agent_store, tenant_id, name, version, AgentStatus.SANDBOX, principal.user_id
        )
    elif record.status != AgentStatus.SANDBOX:
        raise HTTPException(
            status_code=409, detail="Sandbox runs require a validating or sandbox version."
        )
    try:
        report = await _sandbox_runner(http_request, agent_store).run(
            record.spec, tenant_id, principal=principal
        )
    except AgentCompileError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return report.to_dict()


@app.get("/api/v1/agents/{name}/{version}/sandbox")
def studio_get_sandbox(
    name: str,
    version: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:read")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    record = _agent_record_or_404(agent_store, tenant_id, name, version)
    current = agent_store.get_current_version(tenant_id, name)
    if not _can_read(principal, record, current):
        raise HTTPException(status_code=404, detail="Agent not found.")
    latest = agent_store.latest_sandbox_run(tenant_id, name, version)
    if latest is None:
        raise HTTPException(status_code=404, detail="No sandbox run recorded.")
    return {
        **latest.report,
        "run_id": latest.id,
        "status": latest.status,
        "created_at": latest.created_at,
    }


@app.post("/api/v1/agents/{name}/{version}/submit")
def studio_submit_agent(
    name: str,
    version: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:create")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    record = _agent_record_or_404(agent_store, tenant_id, name, version)
    if record.created_by is not None and principal.user_id != record.created_by:
        raise HTTPException(status_code=403, detail="Only the creator can submit this draft.")
    updated = _transition_or_409(
        agent_store, tenant_id, name, version, AgentStatus.PENDING_APPROVAL, principal.user_id
    )
    return _version_summary(updated, agent_store.get_current_version(tenant_id, name))


@app.post("/api/v1/agents/{name}/{version}/publish")
def studio_publish_agent(
    name: str,
    version: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:publish")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    service = _lifecycle_service(http_request, agent_store, app_store)
    break_glass = (
        "disabled-auth demo profile (single anonymous operator)"
        if settings.auth_mode == "disabled"
        else None
    )
    try:
        compiled = service.publish(
            tenant_id, name, version, approver=principal, break_glass_reason=break_glass
        )
    except PermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except AgentPublicationError as error:
        raise _publication_error(error) from error
    return {
        "name": name,
        "version": version,
        "status": "published",
        "checksum": compiled.spec.checksum,
        "worker_ref": {"name": compiled.worker_ref.name, "version": compiled.worker_ref.version},
    }


@app.post("/api/v1/agents/{name}/{version}/reject")
def studio_reject_agent(
    name: str,
    version: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:publish")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    _agent_record_or_404(agent_store, tenant_id, name, version)
    updated = _transition_or_409(
        agent_store, tenant_id, name, version, AgentStatus.REJECTED, principal.user_id
    )
    return _version_summary(updated, agent_store.get_current_version(tenant_id, name))


@app.post("/api/v1/agents/{name}/{version}/disable")
def studio_disable_agent(
    name: str,
    version: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:disable")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    service = _lifecycle_service(http_request, agent_store, app_store)
    try:
        updated = service.disable(tenant_id, name, version, actor=principal)
    except PermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except AgentPublicationError as error:
        raise _publication_error(error) from error
    return _version_summary(updated, agent_store.get_current_version(tenant_id, name))


@app.post("/api/v1/agents/{name}/rollback")
def studio_rollback_agent(
    name: str,
    payload: AgentRollbackRequest,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("agents:publish")),
):
    settings, app_store, agent_store = _studio_stores(http_request)
    principal = _studio_tenant(http_request, _principal, app_store, settings)
    tenant_id = principal.tenant_id or ""
    service = _lifecycle_service(http_request, agent_store, app_store)
    try:
        compiled = service.rollback(
            tenant_id, name, actor=principal, target_version=payload.to_version
        )
    except PermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except AgentPublicationError as error:
        raise _publication_error(error) from error
    return {
        "name": name,
        "version": compiled.version,
        "status": "published",
        "current_version": compiled.version,
        "checksum": compiled.spec.checksum,
    }


@app.post("/api/v1/tasks", response_model=TaskResponse)
async def execute_task_endpoint(
    request: TaskRequest,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("tasks:create")),
):
    _require_tenant(_principal)
    _enforce_token_budget(_principal)
    _task_query = getattr(request, "query", None)
    http_request.state.query_hash = _query_hash(
        _task_query
        if _task_query is not None
        else "; ".join([*getattr(request, "sources", []), *getattr(request, "criteria", [])])
    )
    http_request.state.task_type = request.task_type
    try:
        with trace_span(
            "task.execute",
            {
                "request.id": getattr(http_request.state, "request_id", None),
                "task.type": request.task_type,
                "http.route": "/api/v1/tasks",
            },
        ):
            response = await asyncio.wait_for(
                http_request.app.state.task_registry.execute(request, principal=_principal),
                timeout=http_request.app.state.request_timeout,
            )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="The task exceeded the processing time limit.")
    except TaskExecutionError as error:
        http_request.state.retrieved_chunk_count = error.retrieved_chunk_count
        http_request.state.critic_passed = error.critic_passed
        logger.info("Task was not completed (%s).", type(error).__name__)
        raise HTTPException(status_code=error.status_code, detail=str(error))
    except Exception as error:
        logger.error("Task execution failed (%s).", type(error).__name__)
        raise HTTPException(status_code=500, detail="The task could not be completed.")
    http_request.state.retrieved_chunk_count = (
        response.retrieved_chunk_count
        if response.retrieved_chunk_count is not None
        else len(response.sources)
    )
    http_request.state.citation_count = len(response.sources)
    http_request.state.critic_passed = response.critic_passed
    return response


# --- Durable async jobs (Milestone 4d) ---------------------------------------


class JobEventResponse(BaseModel):
    id: int
    job_id: str
    tenant_id: Optional[str]
    event: str
    actor: str
    detail: dict
    created_at: str


class JobResponse(BaseModel):
    id: str
    status: str
    task_type: str
    tenant_id: Optional[str]
    tenant_slug: Optional[str]
    idempotency_key: Optional[str]
    attempts: int
    max_attempts: int
    error: Optional[str]
    result: Optional[dict]
    cancel_requested: bool
    created_at: str
    started_at: Optional[str]
    finished_at: Optional[str]


def _job_store(http_request: Optional[Request] = None) -> JobStore:
    if http_request is not None:
        app_state = getattr(getattr(http_request, "app", None), "state", None)
        store = getattr(app_state, "job_store", None)
        if store is not None:
            return store
    store = JobStore(load_settings().app_db_file)
    store.init_db()
    return store


def _job_response(record: JobRecord) -> JobResponse:
    return JobResponse(
        id=record.id,
        status=record.status,
        task_type=record.task_type,
        tenant_id=record.tenant_id,
        tenant_slug=record.tenant_slug,
        idempotency_key=record.idempotency_key,
        attempts=record.attempts,
        max_attempts=record.max_attempts,
        error=record.error,
        result=record.result,
        cancel_requested=record.cancel_requested,
        created_at=record.created_at,
        started_at=record.started_at,
        finished_at=record.finished_at,
    )


@app.post("/api/v1/tasks/async", response_model=JobResponse, status_code=202)
def submit_task_job(
    request: TaskRequest,
    http_request: Request,
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    _principal: Principal = Depends(require_scopes("tasks:create")),
):
    _require_tenant(_principal)
    _enforce_token_budget(_principal)
    record, _created = _job_store(http_request).enqueue(
        task_type=request.task_type,
        payload=request.model_dump(mode="json"),
        tenant_id=_principal.tenant_id,
        tenant_slug=_principal.tenant_slug,
        user_id=_principal.user_id,
        email=_principal.email,
        idempotency_key=idempotency_key,
        scopes=sorted(_principal.scopes),
    )
    return _job_response(record)


@app.get("/api/v1/jobs", response_model=List[JobResponse])
def list_task_jobs(
    http_request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    status: Optional[str] = Query(default=None),
    _principal: Principal = Depends(require_scopes("jobs:read")),
):
    _require_tenant(_principal)
    records = _job_store(http_request).list_jobs(
        tenant_id=_principal.tenant_id, status=status, limit=limit
    )
    return [_job_response(record) for record in records]


@app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
def get_task_job(
    job_id: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("jobs:read")),
):
    _require_tenant(_principal)
    record = _job_store(http_request).get(job_id, tenant_id=_principal.tenant_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _job_response(record)


@app.get("/api/v1/jobs/{job_id}/events", response_model=List[JobEventResponse])
def list_task_job_events(
    job_id: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("jobs:read")),
):
    """Audit trail for one job (Milestone 8 #4), tenant-scoped like get."""
    _require_tenant(_principal)
    store = _job_store(http_request)
    if store.get(job_id, tenant_id=_principal.tenant_id) is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return [JobEventResponse(**event) for event in store.list_events(job_id, _principal.tenant_id)]


@app.post("/api/v1/jobs/{job_id}/cancel", response_model=JobResponse)
def cancel_task_job(
    job_id: str,
    http_request: Request,
    _principal: Principal = Depends(require_scopes("jobs:cancel")),
):
    _require_tenant(_principal)
    record = _job_store(http_request).request_cancel(job_id, tenant_id=_principal.tenant_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _job_response(record)


def main() -> None:
    settings = load_settings()
    uvicorn.run(
        "agentic_rag_platform.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
