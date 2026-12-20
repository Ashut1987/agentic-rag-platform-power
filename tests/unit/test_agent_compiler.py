"""Milestone 12 #3: declarative handlers + compile_agent acceptance tests.

Fixture agents for each MVP template compile and execute (qa/summarise
via the workflow registry; extract end-to-end via JobWorker with
telemetry recorded); tenant mismatch and cross-tenant invocation fail
closed; eviction (disable/rollback seam) is effective without restart.
"""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agentic_rag_platform.application.agents import (
    AgentCompileError,
    CompiledAgentRegistry,
    compile_agent,
)
from agentic_rag_platform.application.workflows import TaskExecutionError, build_task_registry
from agentic_rag_platform.auth.service import Principal
from agentic_rag_platform.auth.store import ROLE_SCOPES, AppDbStore
from agentic_rag_platform.conformance import dummy_agent_spec
from agentic_rag_platform.domain.agents import BudgetSpec, PromptSpec, SchemaField
from agentic_rag_platform.domain.tasks import AgentInvokeTask
from agentic_rag_platform.domain.workers import (
    JobBudgetContext,
    reset_current_budget,
    set_current_budget,
)
from agentic_rag_platform.jobs.dispatcher import Dispatcher
from agentic_rag_platform.jobs.worker import JobWorker
from agentic_rag_platform.storage.jobs import JobStore
from agentic_rag_platform.storage.request_metrics import initialize_metrics_store

CITATION = {
    "id": "chunk-1",
    "doc_id": "doc-1",
    "doc_version": "v1",
    "source": "kb-main/notes.txt",
    "title": "notes",
    "document_type": "txt",
    "date": "",
    "section": "",
    "chunk_index": 0,
    "content": "Ada owns the project.",
    "score": 0.9,
}


class FakeGraphExecutor:
    def __init__(self):
        self.seen = []

    async def ainvoke(self, request):
        self.seen.append(request)
        return {"generation": "The project ends in June.", "reranked_documents": [CITATION]}


class FakeRetrievalExecutor:
    async def ainvoke(self, _request):
        return {"reranked_documents": [CITATION]}


def _llm(content, usage=None):
    return SimpleNamespace(
        ainvoke=AsyncMock(
            return_value=SimpleNamespace(
                content=content,
                usage_metadata=usage
                or {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            )
        )
    )


def _registry(generator=None):
    graph = FakeGraphExecutor()
    registry = build_task_registry(
        SimpleNamespace(generator_llm=generator or _llm("{}"), critic_llm=SimpleNamespace()),
        graph,
        FakeRetrievalExecutor(),
    )
    return registry, graph


def _principal(tenant_id):
    return Principal(
        user_id="user-1",
        email="maintainer@acme.test",
        tenant_id=tenant_id,
        tenant_slug="acme",
        roles=["maintainer"],
        scopes=set(ROLE_SCOPES["maintainer"]),
        auth_type="jwt",
    )


def _spec(template, name="support_qa", version="1.0.0", **overrides):
    overrides.setdefault("sources", ["kb-main"])
    overrides.setdefault("prompt", PromptSpec(template_id=template, parameters={}))
    return dummy_agent_spec(template_id=template, name=name, version=version, **overrides)


def _invoke(agent, **input_fields):
    return AgentInvokeTask(
        task_type="agent_invoke",
        agent_name=agent.name,
        agent_version=agent.version,
        input=input_fields,
    )


class CompileAgentTests(unittest.TestCase):
    def setUp(self):
        self.registry, self.graph = _registry()

    def test_tenant_mismatch_and_missing_principal_fail_closed(self):
        spec = _spec("qa_retrieval")
        with self.assertRaises(AgentCompileError):
            compile_agent(
                spec, "tenant-a", principal=_principal("tenant-b"), workflow_registry=self.registry
            )
        with self.assertRaises(AgentCompileError):
            compile_agent(spec, "tenant-a", principal=None, workflow_registry=self.registry)

    def test_empty_sources_rejected_at_compile_for_retrieval_templates(self):
        # PR #73 review: qa/extract must declare sources at compile time;
        # an empty boundary must never mean "search everything".
        for template in ("qa_retrieval", "extract_structured"):
            with self.assertRaises(AgentCompileError, msg=template):
                compile_agent(
                    _spec(
                        template,
                        sources=[],
                        output_schema=[SchemaField(name="owner", kind="text")],
                    ),
                    "tenant-a",
                    principal=_principal("tenant-a"),
                    workflow_registry=self.registry,
                )

    def test_extract_empty_output_schema_rejected_at_compile(self):
        with self.assertRaises(AgentCompileError):
            compile_agent(
                _spec("extract_structured", name="extractor", output_schema=[]),
                "tenant-a",
                principal=_principal("tenant-a"),
                workflow_registry=self.registry,
            )

    def test_mismatched_prompt_template_rejected_at_compile(self):
        spec = _spec(
            "qa_retrieval",
            prompt=PromptSpec(template_id="summarise", parameters={}),
        )
        with self.assertRaises(AgentCompileError):
            compile_agent(
                spec, "tenant-a", principal=_principal("tenant-a"), workflow_registry=self.registry
            )

    def test_pinned_source_outside_declared_rejected_at_compile(self):
        spec = _spec(
            "qa_retrieval",
            prompt=PromptSpec(template_id="qa_retrieval", parameters={"source": "kb-other"}),
        )
        with self.assertRaises(AgentCompileError):
            compile_agent(
                spec, "tenant-a", principal=_principal("tenant-a"), workflow_registry=self.registry
            )

    def test_unknown_spec_prompt_parameter_rejected_at_compile(self):
        spec = _spec(
            "qa_retrieval",
            prompt=PromptSpec(template_id="qa_retrieval", parameters={"top_k": 5}),
        )
        with self.assertRaises(AgentCompileError):
            compile_agent(
                spec, "tenant-a", principal=_principal("tenant-a"), workflow_registry=self.registry
            )

    def test_compiled_refs_are_tenant_qualified_and_governed(self):
        compiled_a = compile_agent(
            _spec("qa_retrieval"),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=self.registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        compiled_b = compile_agent(
            _spec("qa_retrieval", name="other_qa"),
            "tenant-b",
            principal=_principal("tenant-b"),
            workflow_registry=self.registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        self.assertNotEqual(compiled_a.worker_ref.name, compiled_b.worker_ref.name)
        self.assertRegex(compiled_a.worker_ref.name, r"^[a-z][a-z0-9_-]{0,79}$")
        self.assertTrue(compiled_a.worker_spec.tenant_scoped)
        self.assertEqual(compiled_a.worker_spec.kind.value, "hybrid")
        self.assertIsNone(compiled_a.pipeline_ref)

    def test_duplicate_compile_rejected(self):
        compiled_registry = CompiledAgentRegistry()
        compile_agent(
            _spec("qa_retrieval"),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=self.registry,
            compiled_registry=compiled_registry,
        )
        with self.assertRaises(AgentCompileError):
            compile_agent(
                _spec("qa_retrieval"),
                "tenant-a",
                principal=_principal("tenant-a"),
                workflow_registry=self.registry,
                compiled_registry=compiled_registry,
            )

    def test_dispatcher_resolves_agent_invoke(self):
        decision = Dispatcher().resolve("agent_invoke", None)
        self.assertEqual(decision.pipeline_name, "agent_invoke")
        self.assertEqual(decision.source, "task_default")


class AgentExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_qa_retrieval_executes_and_defaults_single_source(self):
        registry, graph = _registry()
        compiled = compile_agent(
            _spec("qa_retrieval"),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        response = await registry.execute(
            _invoke(compiled, query="When does it end?"), principal=_principal("tenant-a")
        )
        self.assertEqual(response.task_type, "agent_invoke")
        self.assertEqual(response.result.value["answer"], "The project ends in June.")
        self.assertEqual(response.sources[0].chunk_id, "chunk-1")
        # Single spec source becomes the retrieval default.
        self.assertEqual(graph.seen[-1]["source"], "kb-main")

    async def test_cross_tenant_invocation_denied(self):
        registry, _graph = _registry()
        compiled = compile_agent(
            _spec("qa_retrieval"),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        with self.assertRaises(TaskExecutionError) as caught:
            await registry.execute(_invoke(compiled, query="q?"), principal=_principal("tenant-b"))
        self.assertEqual(caught.exception.status_code, 404)

    async def test_multi_source_invocation_must_name_a_declared_source(self):
        # PR #73 review probe: multiple declared sources + omitted source
        # must not fall back to an unrestricted namespace search.
        registry, graph = _registry(generator=_llm('{"values":{"owner":"Ada"}}'))
        compiled_registry = CompiledAgentRegistry()
        qa = compile_agent(
            _spec("qa_retrieval", sources=["kb-main", "kb-other"]),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=compiled_registry,
        )
        extract = compile_agent(
            _spec(
                "extract_structured",
                name="extractor",
                sources=["kb-main", "kb-other"],
                output_schema=[SchemaField(name="owner", kind="text")],
            ),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=compiled_registry,
        )
        for agent, bad_input in (
            (qa, {"query": "q?"}),
            (extract, {"query": "q?"}),
        ):
            with self.assertRaises(TaskExecutionError) as caught:
                await registry.execute(
                    _invoke(agent, **bad_input), principal=_principal("tenant-a")
                )
            self.assertEqual(caught.exception.status_code, 422, agent.template_id)

        response = await registry.execute(
            _invoke(qa, query="q?", source="kb-other"), principal=_principal("tenant-a")
        )
        self.assertEqual(response.result.value["answer"], "The project ends in June.")
        self.assertEqual(graph.seen[-1]["source"], "kb-other")

    async def test_empty_source_summarise_direct_only_and_arbitrary_source_rejected(self):
        # PR #73 review: direct-text summarise may compile with empty
        # sources, but any supplied source (direct or retrieved) outside
        # the (empty) declared boundary is rejected.
        registry, _graph = _registry(generator=_llm("Short summary."))
        compiled = compile_agent(
            _spec("summarise", name="summariser", sources=[]),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        direct = await registry.execute(
            _invoke(compiled, text="A long piece of text."), principal=_principal("tenant-a")
        )
        self.assertEqual(direct.result.value["summary"], "Short summary.")

        for bad_input in (
            {"text": "A long piece of text.", "source": "foreign-source"},
            {"query": "q?", "source": "foreign-source"},
            {"query": "q?"},
        ):
            with self.assertRaises(TaskExecutionError) as caught:
                await registry.execute(
                    _invoke(compiled, **bad_input), principal=_principal("tenant-a")
                )
            self.assertEqual(caught.exception.status_code, 422, bad_input)

    async def test_unknown_input_parameter_and_foreign_source_rejected(self):
        registry, _graph = _registry()
        compiled = compile_agent(
            _spec("qa_retrieval"),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        for bad_input in ({"query": "q?", "bogus": 1}, {"query": "q?", "source": "kb-other"}):
            with self.assertRaises(TaskExecutionError) as caught:
                await registry.execute(
                    _invoke(compiled, **bad_input), principal=_principal("tenant-a")
                )
            self.assertEqual(caught.exception.status_code, 422, bad_input)

    async def test_extract_fields_derived_from_output_schema(self):
        registry, _graph = _registry(generator=_llm('{"values":{"owner":"Ada"}}'))
        compiled = compile_agent(
            _spec(
                "extract_structured",
                name="extractor",
                output_schema=[SchemaField(name="owner", kind="text")],
            ),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        self.assertIsNotNone(compiled.pipeline_ref)
        response = await registry.execute(
            _invoke(compiled, query="Who owns it?"), principal=_principal("tenant-a")
        )
        self.assertEqual(response.result.value["values"], {"owner": "Ada"})

        with self.assertRaises(TaskExecutionError) as caught:
            await registry.execute(
                _invoke(compiled, query="Who?", fields=[{"name": "other"}]),
                principal=_principal("tenant-a"),
            )
        self.assertEqual(caught.exception.status_code, 422)

    async def test_summarise_direct_text_and_retrieved(self):
        registry, _graph = _registry(generator=_llm("Short summary."))
        compiled = compile_agent(
            _spec("summarise", name="summariser"),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        direct = await registry.execute(
            _invoke(compiled, text="A long piece of text."), principal=_principal("tenant-a")
        )
        self.assertEqual(direct.result.value["summary"], "Short summary.")
        self.assertEqual(direct.sources, [])

        retrieved = await registry.execute(
            _invoke(compiled, query="Summarise the project end date."),
            principal=_principal("tenant-a"),
        )
        self.assertEqual(retrieved.result.value["summary"], "Short summary.")
        self.assertEqual(len(retrieved.sources), 1)

        for bad_input in ({"text": "x", "query": "y"}, {}):
            with self.assertRaises(TaskExecutionError) as caught:
                await registry.execute(
                    _invoke(compiled, **bad_input), principal=_principal("tenant-a")
                )
            self.assertEqual(caught.exception.status_code, 422, bad_input)

    async def test_agent_budget_cap_is_min_with_job_budget(self):
        registry, _graph = _registry()
        compiled = compile_agent(
            _spec(
                "qa_retrieval",
                budget=BudgetSpec(timeout_s=60.0, tokens=5, llm_calls=5),
            ),
            "tenant-a",
            principal=_principal("tenant-a"),
            workflow_registry=registry,
            compiled_registry=CompiledAgentRegistry(),
        )
        budget = JobBudgetContext(token_budget=1000, max_llm_calls=100, tokens_used=100)
        token = set_current_budget(budget)
        try:
            with self.assertRaises(TaskExecutionError) as caught:
                await registry.execute(
                    _invoke(compiled, query="q?"), principal=_principal("tenant-a")
                )
        finally:
            reset_current_budget(token)
        self.assertEqual(caught.exception.status_code, 429)
        # Caller budget restored untouched after the tightened execution.
        self.assertEqual((budget.token_budget, budget.max_llm_calls), (1000, 100))

    async def test_evict_is_immediate_and_prior_version_survives(self):
        registry, _graph = _registry(generator=_llm('{"values":{"owner":"Ada"}}'))
        compiled_registry = CompiledAgentRegistry()
        workers = registry.worker_registry
        for version in ("1.0.0", "1.1.0"):
            compile_agent(
                _spec(
                    "extract_structured",
                    name="extractor",
                    version=version,
                    output_schema=[SchemaField(name="owner", kind="text")],
                ),
                "tenant-a",
                principal=_principal("tenant-a"),
                workflow_registry=registry,
                compiled_registry=compiled_registry,
            )

        def invoke(version):
            return AgentInvokeTask(
                task_type="agent_invoke",
                agent_name="extractor",
                agent_version=version,
                input={"query": "Who?"},
            )

        await registry.execute(invoke("1.1.0"), principal=_principal("tenant-a"))
        self.assertTrue(compiled_registry.evict("tenant-a", "extractor", "1.1.0"))

        with self.assertRaises(TaskExecutionError) as caught:
            await registry.execute(invoke("1.1.0"), principal=_principal("tenant-a"))
        self.assertEqual(caught.exception.status_code, 404)

        # Prior version still serves; evicted refs are gone from both registries.
        response = await registry.execute(invoke("1.0.0"), principal=_principal("tenant-a"))
        self.assertEqual(response.result.value["values"], {"owner": "Ada"})
        current = compiled_registry.get("tenant-a", "extractor", "1.0.0")
        self.assertIn(current.worker_ref, workers)
        with self.assertRaises(KeyError):
            compiled_registry.pipelines.resolve("pipe", "1.1.0")


class _PromptRouterLLM:
    """Fake generator: extraction JSON vs summarise text by prompt shape."""

    def __init__(self):
        self.ainvoke = AsyncMock(side_effect=self._respond)

    @staticmethod
    async def _respond(prompt):
        content = (
            "Short summary." if prompt.startswith("Summarise") else '{"values":{"owner":"Ada"}}'
        )
        return SimpleNamespace(
            content=content,
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )


class AgentJobWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_template_agents_execute_via_job_worker_with_telemetry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / "app.sqlite3"
            telemetry = root / "metrics.sqlite3"
            initialize_metrics_store(telemetry)
            auth_store = AppDbStore(db)
            auth_store.init_db()
            tenant = auth_store.create_tenant("acme", "Acme Corp")
            store = JobStore(db)
            store.init_db()
            registry, _graph = _registry(generator=_PromptRouterLLM())
            compiled_registry = CompiledAgentRegistry()
            agents = {
                "qa_retrieval": compile_agent(
                    _spec("qa_retrieval", name="support_qa"),
                    tenant.id,
                    principal=_principal(tenant.id),
                    workflow_registry=registry,
                    compiled_registry=compiled_registry,
                ),
                "extract_structured": compile_agent(
                    _spec(
                        "extract_structured",
                        name="extractor",
                        output_schema=[SchemaField(name="owner", kind="text")],
                    ),
                    tenant.id,
                    principal=_principal(tenant.id),
                    workflow_registry=registry,
                    compiled_registry=compiled_registry,
                ),
                "summarise": compile_agent(
                    _spec("summarise", name="summariser"),
                    tenant.id,
                    principal=_principal(tenant.id),
                    workflow_registry=registry,
                    compiled_registry=compiled_registry,
                ),
            }
            inputs = {
                "qa_retrieval": {"query": "When does it end?"},
                "extract_structured": {"query": "Who owns it?"},
                "summarise": {"text": "A long piece of text."},
            }
            jobs = {}
            for template, agent in agents.items():
                job, _created = store.enqueue(
                    task_type="agent_invoke",
                    payload={
                        "task_type": "agent_invoke",
                        "agent_name": agent.name,
                        "agent_version": agent.version,
                        "input": inputs[template],
                    },
                    tenant_id=tenant.id,
                    scopes=["tasks:create"],
                )
                jobs[template] = job
            worker = JobWorker(
                store,
                registry,
                worker_id="w1",
                retry_base_seconds=0,
                lease_seconds=60,
                telemetry_path=telemetry,
                app_db_path=db,
                dispatcher=Dispatcher(),
            )
            for _ in agents:
                self.assertTrue(await worker.run_once())

            expected_values = {
                "qa_retrieval": ("answer", "The project ends in June."),
                "extract_structured": ("values", {"owner": "Ada"}),
                "summarise": ("summary", "Short summary."),
            }
            with closing(sqlite3.connect(telemetry)) as conn:
                for template, job in jobs.items():
                    record = store.get(job.id)
                    self.assertEqual(record.status, "succeeded", template)
                    self.assertEqual(record.result["task_type"], "agent_invoke")
                    key, expected = expected_values[template]
                    self.assertEqual(record.result["result"]["value"][key], expected, template)
                    row = conn.execute(
                        "SELECT tokens_in, tokens_out, status_code FROM request_metrics"
                        " WHERE request_id = ?",
                        (job.id,),
                    ).fetchone()
                    self.assertIsNotNone(row, template)
                    self.assertEqual(row[2], 200, template)
                    if template != "qa_retrieval":
                        # LLM-template jobs attribute usage tokens in telemetry.
                        self.assertEqual(row[:2], (10, 5), template)


if __name__ == "__main__":
    unittest.main()
