"""Spike overlay workers: one site-specific parser, one rules worker.

These are overlay-owned (this spike is disposable proof, not product):
the kernel contracts they use are the Milestone 7 WorkerSpec/pipeline
registries plus the Milestone 9 ingestion DTOs. No kernel module was
changed to run them.
"""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict

from agentic_rag_platform.domain.workers import WorkerKind, WorkerRegistry, WorkerSpec
from agentic_rag_platform.retrieval.graph_workers import (
    GraphWorkerInput,
    GraphWorkerOutput,
)

SPIKE_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_FILES = {
    "nightly-handbook": "handbook.txt",
    "policy-feed": "policy.txt",
}


def _fixture_parser(payload: GraphWorkerInput) -> GraphWorkerOutput:
    state = payload.model_dump(exclude_none=True)
    source_name = state.get("source_name") or payload.query
    filename = FIXTURE_FILES.get(source_name or "")
    if filename is None:
        raise ValueError(f"unknown spike source: {source_name!r}")
    content = (SPIKE_ROOT / "fixtures" / filename).read_text(encoding="utf-8")
    document = {
        "source": filename,
        "title": Path(filename).stem,
        "document_type": "txt",
        "date": "",
        "section": "",
        "doc_id": hashlib.sha256(filename.encode("utf-8")).hexdigest(),
        "doc_version": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "content": content,
    }
    return GraphWorkerOutput(documents=[document])


_LEAVE = re.compile(r"(\d+) days of annual leave")
_CARRY = re.compile(r"maximum of (\d+) unused annual leave days")
_PASSWORD = re.compile(r"at least (\d+) characters")


def _rules_worker(payload: GraphWorkerInput) -> GraphWorkerOutput:
    state = payload.model_dump(exclude_none=True)
    rules = []
    for document in state.get("documents") or []:
        entry: Dict[str, Any] = {"source": document.get("source")}
        content = document.get("content") or ""
        leave = _LEAVE.search(content)
        if leave:
            entry["leave_days"] = int(leave.group(1))
        carry = _CARRY.search(content)
        if carry:
            entry["carry_forward_days"] = int(carry.group(1))
        password = _PASSWORD.search(content)
        if password:
            entry["password_min_length"] = int(password.group(1))
        rules.append(entry)
    return GraphWorkerOutput(rules=rules)


def register_spike_workers(registry=None) -> WorkerRegistry:
    registry = registry or WorkerRegistry()
    registry.register(
        WorkerSpec(
            name="handbook_listing",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_fixture_parser,
            tenant_scoped=True,
        )
    )
    registry.register(
        WorkerSpec(
            name="handbook_rules",
            version="1.0.0",
            kind=WorkerKind.SCRIPT,
            input_schema=GraphWorkerInput,
            output_schema=GraphWorkerOutput,
            handler=_rules_worker,
            tenant_scoped=True,
        )
    )
    return registry
