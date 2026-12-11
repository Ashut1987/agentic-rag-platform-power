"""Spike composition root: sources -> scheduler -> dispatcher -> pipeline
-> ingestion stages -> evaluation, using only kernel contracts.

`run_spike` is dependency-injected for tests (fake embeddings/store);
`main()` wires the real kernel providers for a manual demo run.
"""

import asyncio
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from agentic_rag_platform.application.workers import execute_worker
from agentic_rag_platform.config import load_settings
from agentic_rag_platform.domain.profiles import bootstrap_general_profile
from agentic_rag_platform.evaluation.models import GoldenQuestion
from agentic_rag_platform.evaluation.runner import EvaluationRunner
from agentic_rag_platform.ingestion.chunkers import build_chunker
from agentic_rag_platform.ingestion.framework import (
    ActivateCorpusInput,
    ChunkDocumentsInput,
    EmbedChunksInput,
    LoadedDocument,
    UpsertChunksInput,
    register_ingestion_workers,
)
from agentic_rag_platform.ingestion.sources import load_sources, register_source_schedules
from agentic_rag_platform.jobs.dispatcher import Dispatcher
from agentic_rag_platform.providers.embeddings import build_embedding_provider
from agentic_rag_platform.providers.vector_store import build_vector_store
from agentic_rag_platform.retrieval.service import RetrievalService
from agentic_rag_platform.storage.active_namespace import ActiveNamespaceStore
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.schedules import ScheduleStore

from .pipeline import compile_spike_pipeline

SPIKE_ROOT = Path(__file__).resolve().parents[1]
TENANT_ID = "t1"
TENANT_SLUG = "acme"
STAKE_PRESET = "private-pilot"


async def run_spike(
    *,
    db_path: Path,
    embeddings: Any = None,
    vector_store: Any = None,
    manifest_store: Any = None,
) -> Dict[str, Any]:
    profile = bootstrap_general_profile()
    embeddings = embeddings or build_embedding_provider(profile)
    settings = load_settings()
    vector_store = vector_store or build_vector_store(settings)
    manifest_store = manifest_store or ActiveNamespaceStore(settings.active_namespace_file)

    schedules = ScheduleStore(db_path)
    schedules.init_db()
    jobs = JobStore(db_path)
    jobs.init_db()

    specs = load_sources(SPIKE_ROOT / "sources.yaml")
    records = register_source_schedules(
        schedules, specs, tenant_id=TENANT_ID, tenant_slug=TENANT_SLUG
    )
    if not records:
        raise RuntimeError("no enabled spike sources registered")

    dispatcher = Dispatcher()
    dispatcher.register_route("ingest_source", STAKE_PRESET, "overlay_spike", "1.0.0")
    decision = dispatcher.resolve("ingest_source", STAKE_PRESET)

    due_at = datetime.fromisoformat(records[0].next_run_at)
    materialised = schedules.materialise_due(due_at, jobs)
    if not materialised:
        raise RuntimeError("fixture source schedule did not materialise a job")
    job = materialised[0]

    compiled, _spec, _registry = compile_spike_pipeline()
    state = await compiled.ainvoke({"query": "", "source_name": job.payload["source_name"]})
    documents = [LoadedDocument.model_validate(doc) for doc in state["documents"]]
    rules = state["rules"]

    staging_namespace = f"spike-staging-{uuid.uuid4().hex[:8]}"
    ingestion = register_ingestion_workers(
        chunker=build_chunker(profile),
        embeddings=embeddings,
        vector_store=vector_store,
        namespace_store=manifest_store,
        index_ready_timeout_seconds=60.0,
    )
    chunked = await execute_worker(
        ingestion, "chunk_documents", ChunkDocumentsInput(documents=documents)
    )
    embedded = await execute_worker(
        ingestion, "embed_chunks", EmbedChunksInput(chunks=chunked.chunks)
    )
    upserted = await execute_worker(
        ingestion,
        "upsert_chunks",
        UpsertChunksInput(vectors=embedded.vectors, staging_namespace=staging_namespace),
    )
    activated = await execute_worker(
        ingestion,
        "activate_corpus",
        ActivateCorpusInput(
            staging_namespace=staging_namespace,
            expected_count=upserted.count,
            timeout_seconds=60.0,
        ),
    )

    service = RetrievalService(
        vector_store=vector_store,
        embeddings=embeddings,
        active_namespace_store=manifest_store,
        namespace="portfolio-documents",
        profile=profile,
    )
    report = await EvaluationRunner(service).evaluate(
        [
            GoldenQuestion(
                id="spike-leave",
                question="How many days of annual leave per year?",
                expected_sources=["handbook.txt"],
            ),
            GoldenQuestion(
                id="spike-carry",
                question="How many unused annual leave days may be carried forward?",
                expected_sources=["handbook.txt"],
            ),
        ]
    )
    return {
        "job_id": job.id,
        "decision": {
            "pipeline_name": decision.pipeline_name,
            "pipeline_version": decision.pipeline_version,
            "source": decision.source,
        },
        "rules": rules,
        "ingested": activated.count,
        "activated_namespace": activated.activated_namespace,
        "evaluation": report["metrics"],
    }


def main() -> None:
    db_path = Path(".onboard/spike/app.sqlite3")
    result = asyncio.run(run_spike(db_path=db_path))
    print(result)


if __name__ == "__main__":
    main()
