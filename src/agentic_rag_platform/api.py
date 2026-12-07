import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import List, Literal, Optional
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .application.workflows import TaskExecutionError, build_task_registry
from .domain.tasks import (
    SourceCitation,
    TaskRequest,
    TaskResponse,
)
from .retrieval.graph import ProductionAgentGraph
from .storage.request_metrics import (
    initialize_metrics_store,
    read_dashboard_metrics,
    record_rating,
    record_request,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    initialize_metrics_store()
    graph = ProductionAgentGraph()
    application.state.agent_executor = graph.build_graph()
    application.state.retrieval_executor = graph.build_retrieval_graph()
    application.state.agent_system = graph
    application.state.task_registry = build_task_registry(
        graph,
        application.state.agent_executor,
        application.state.retrieval_executor,
    )
    request_timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "300"))
    worst_case = graph.worst_case_llm_seconds()
    if request_timeout < worst_case:
        logger.warning(
            "REQUEST_TIMEOUT_SECONDS=%.0fs is below the retrieval worst case of %.0fs.",
            request_timeout,
            worst_case,
        )
    application.state.request_timeout = request_timeout
    yield


app = FastAPI(
    title="Agentic RAG Core Gateway API",
    description="API for the local Agentic RAG document assistant.",
    version="1.2.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(
        ","
    )
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

TRACKED_ROUTES = {"/api/v1/query", "/api/v1/tasks"}


async def _record_request_safely(*args) -> None:
    try:
        await run_in_threadpool(record_request, *args)
    except Exception as error:
        logger.warning(
            "Request metrics could not be recorded (%s).",
            type(error).__name__,
        )


@app.middleware("http")
async def collect_request_metrics(request: Request, call_next):
    route = request.url.path
    if route not in TRACKED_ROUTES:
        return await call_next(request)

    request_id = uuid4().hex
    request.state.request_id = request_id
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
    )
    response.headers["X-Request-ID"] = request_id
    return response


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
async def query_agent_endpoint(request: QueryRequest, http_request: Request):
    try:
        final_state = await asyncio.wait_for(
            http_request.app.state.agent_executor.ainvoke(
                {
                    "query": request.query,
                    "document_type": request.document_type,
                    "source": request.source,
                    "loop_count": 0,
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
    http_request.state.critic_passed = not bool(final_state.get("rejected"))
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


@app.get("/api/v1/monitoring/summary")
def monitoring_summary(days: int = Query(default=7, ge=1, le=90)):
    return read_dashboard_metrics(days=days)


@app.post("/api/v1/monitoring/ratings")
def submit_feedback(request: FeedbackRequest):
    if not record_rating(request.request_id, request.rating):
        raise HTTPException(status_code=404, detail="Query request was not found.")
    return {"status": "saved"}


@app.post("/api/v1/tasks", response_model=TaskResponse)
async def execute_task_endpoint(request: TaskRequest, http_request: Request):
    http_request.state.task_type = request.task_type
    try:
        response = await asyncio.wait_for(
            http_request.app.state.task_registry.execute(request),
            timeout=http_request.app.state.request_timeout,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="The task exceeded the processing time limit.")
    except TaskExecutionError as error:
        logger.info("Task was not completed (%s).", type(error).__name__)
        raise HTTPException(status_code=error.status_code, detail=str(error))
    except Exception as error:
        logger.error("Task execution failed (%s).", type(error).__name__)
        raise HTTPException(status_code=500, detail="The task could not be completed.")
    http_request.state.retrieved_chunk_count = len(response.sources)
    http_request.state.citation_count = len(response.sources)
    return response


def main() -> None:
    uvicorn.run(
        "agentic_rag_platform.api:app",
        host=os.getenv("API_HOST", "127.0.0.1"),
        port=int(os.getenv("API_PORT", "8000")),
        reload=False,
    )


if __name__ == "__main__":
    main()
