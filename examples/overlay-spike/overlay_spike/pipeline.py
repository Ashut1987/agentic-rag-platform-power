"""Spike pipeline definition (parser -> rules) over kernel registries."""

from typing import Any, Dict, List, Optional, TypedDict

from agentic_rag_platform.domain.workers import WorkerRegistry
from agentic_rag_platform.retrieval.pipeline import (
    PipelineEdge,
    PipelineSpec,
    compile_pipeline,
)

from .workers import register_spike_workers


class SpikeState(TypedDict, total=False):
    query: str
    source_name: str
    documents: List[Dict[str, Any]]
    rules: List[Dict[str, Any]]


def build_spike_pipeline(registry: Optional[WorkerRegistry] = None):
    """Return (PipelineSpec, WorkerRegistry) for the spike pipeline."""
    registry = register_spike_workers(registry)
    spec = PipelineSpec(
        name="overlay_spike",
        version="1.0.0",
        workers=[
            registry.resolve("handbook_listing", "1.0.0").ref,
            registry.resolve("handbook_rules", "1.0.0").ref,
        ],
        entry="handbook_listing",
        edges=[PipelineEdge(source="handbook_listing", target="handbook_rules")],
    )
    return spec, registry


def compile_spike_pipeline(registry: Optional[WorkerRegistry] = None):
    spec, registry = build_spike_pipeline(registry)
    return compile_pipeline(spec, registry, {}, state_schema=SpikeState), spec, registry
