"""Milestone 12 #5: sandbox evaluation runner + publish gate tests.

Per-template pass fixtures, a failing-terms fixture, budget exhaustion
stopping the run as `budget_blocked`, persisted evidence linked to the
version checksum, and the strict D6 gate: entering `pending_approval`
requires the latest sandbox run for that checksum to have passed.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agentic_rag_platform.application.agent_sandbox import SandboxRunner
from agentic_rag_platform.application.workflows import TaskExecutionError, build_task_registry
from agentic_rag_platform.auth.service import Principal
from agentic_rag_platform.auth.store import ROLE_SCOPES
from agentic_rag_platform.conformance import dummy_agent_spec
from agentic_rag_platform.domain.agents import (
    AgentSpecError,
    AgentStatus,
    BudgetSpec,
    PromptSpec,
    SchemaField,
)
from agentic_rag_platform.domain.tasks import AgentInvokeTask
from agentic_rag_platform.storage.agents import AgentRegistryStore

USAGE = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}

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
    "content": "Ada owns the project. The project ends in June. The budget is 100 dollars.",
    "score": 0.9,
}

REFUSAL_TEXT = "I don't have enough evidence in the indexed documents to answer that reliably."


class QueryAwareGraph:
    async def ainvoke(self, request):
        query = request["query"]
        if "launch code" in query:
            return {"generation": REFUSAL_TEXT, "reranked_documents": [], "rejected": True}
        if "budget" in query:
            return {"generation": "The budget is 100 dollars.", "reranked_documents": [CITATION]}
        return {"generation": "The project ends in June.", "reranked_documents": [CITATION]}


class QueryAwareRetrieval:
    async def ainvoke(self, request):
        if "launch code" in request["query"]:
            return {"reranked_documents": [], "rejected": True}
        return {"reranked_documents": [CITATION]}


def _llm(content, usage=USAGE):
    return SimpleNamespace(
        ainvoke=AsyncMock(return_value=SimpleNamespace(content=content, usage_metadata=usage))
    )


def _summarise_llm():
    async def respond(prompt):
        if "enough evidence" in prompt:
            content = REFUSAL_TEXT
        elif "budget is" in prompt:
            content = "The budget is 100 dollars."
        else:
            content = "The project ends in June."
        return SimpleNamespace(content=content, usage_metadata=USAGE)

    return SimpleNamespace(ainvoke=AsyncMock(side_effect=respond))


def _principal(tenant_id, user_id="maintainer-1"):
    return Principal(
        user_id=user_id,
        email="maintainer@acme.test",
        tenant_id=tenant_id,
        tenant_slug="acme",
        roles=["maintainer"],
        scopes=set(ROLE_SCOPES["maintainer"]),
        auth_type="jwt",
    )


def _eval(answer_terms=("June",)):
    return [
        {
            "id": "end-date",
            "question": "When does the project end?",
            "expected_terms": list(answer_terms),
        },
        {"id": "budget", "question": "What is the budget?", "expected_terms": ["budget"]},
        {"id": "refusal", "question": "What is the launch code?", "expected_refusal": True},
    ]


def _spec(template, name, *, evaluation=None, **overrides):
    values = {
        "template_id": template,
        "name": name,
        "prompt": PromptSpec(template_id=template, parameters={}),
        "sources": ["kb-main"],
        "evaluation": evaluation if evaluation is not None else _eval(),
    }
    values.update(overrides)
    return dummy_agent_spec(**values)


class SandboxRunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = AgentRegistryStore(Path(self._tmp.name) / "agents.sqlite3")
        self.store.init_db()
        self.tenant_id = "tenant-a"

    def tearDown(self):
        self._tmp.cleanup()

    def _sandbox_spec(self, spec, created_by="creator-1"):
        self.store.create_version(self.tenant_id, spec, created_by=created_by)
        self.store.transition(
            self.tenant_id, spec.name, spec.version, AgentStatus.VALIDATING, actor=created_by
        )
        record = self.store.transition(
            self.tenant_id, spec.name, spec.version, AgentStatus.SANDBOX, actor=created_by
        )
        return record.spec

    def _runner(self, graph=None, retrieval=None, generator=None):
        registry = build_task_registry(
            SimpleNamespace(generator_llm=generator or _llm("{}"), critic_llm=SimpleNamespace()),
            graph or QueryAwareGraph(),
            retrieval or QueryAwareRetrieval(),
        )
        return SandboxRunner(registry, store=self.store), registry

    async def test_qa_sandbox_passes_and_persists_evidence(self):
        spec = self._sandbox_spec(_spec("qa_retrieval", "support_qa"))
        runner, _registry = self._runner()
        report = await runner.run(spec, self.tenant_id, principal=_principal(self.tenant_id))

        self.assertEqual(report.status, "passed", report.cases)
        self.assertTrue(all(c.passed for c in report.cases))
        self.assertEqual(report.cost_class, spec.model_tier)
        self.assertGreaterEqual(report.cases[0].latency_ms, 0)
        # Raw answer text is opt-in only: digest + length by default.
        self.assertIsNone(report.cases[0].answer)
        self.assertEqual(len(report.cases[0].answer_sha256), 64)

        persisted = self.store.latest_sandbox_run(self.tenant_id, spec.name, spec.version)
        self.assertIsNotNone(persisted)
        self.assertEqual(persisted.id, report.run_id)
        self.assertEqual(persisted.checksum, spec.checksum)
        self.assertEqual(persisted.status, "passed")
        self.assertEqual(persisted.report["totals"]["cases_passed"], 3)

    async def test_extract_and_summarise_sandbox_pass(self):
        extract_spec = self._sandbox_spec(
            _spec(
                "extract_structured",
                "extractor",
                evaluation=[
                    {"id": "owner", "question": "Who owns the project?", "expected_terms": ["Ada"]},
                    {"id": "budget", "question": "What is the budget?", "expected_terms": []},
                    {
                        "id": "refusal",
                        "question": "What is the launch code?",
                        "expected_refusal": True,
                    },
                ],
                output_schema=[SchemaField(name="owner", kind="text")],
            ),
            created_by="creator-2",
        )
        runner, _ = self._runner(generator=_llm('{"values":{"owner":"Ada"}}'))
        report = await runner.run(
            extract_spec, self.tenant_id, principal=_principal(self.tenant_id)
        )
        self.assertEqual(report.status, "passed", [(c.case_id, c.reason) for c in report.cases])
        self.assertGreater(report.tokens_in, 0)  # extraction generation metered

        summarise_spec = self._sandbox_spec(
            _spec("summarise", "summariser"), created_by="creator-3"
        )
        runner, _ = self._runner(generator=_summarise_llm())
        report = await runner.run(
            summarise_spec, self.tenant_id, principal=_principal(self.tenant_id)
        )
        self.assertEqual(report.status, "passed", [(c.case_id, c.reason) for c in report.cases])
        self.assertTrue(report.cases[-1].refused)

    async def test_failing_terms_fail_run_and_block_gate(self):
        spec = self._sandbox_spec(
            _spec("qa_retrieval", "support_qa", evaluation=_eval(answer_terms=("December",)))
        )
        runner, _ = self._runner()
        report = await runner.run(spec, self.tenant_id, principal=_principal(self.tenant_id))
        self.assertEqual(report.status, "failed")

    async def test_budget_exhaustion_stops_run_as_budget_blocked(self):
        spec = self._sandbox_spec(
            _spec(
                "summarise",
                "summariser",
                budget=BudgetSpec(timeout_s=60.0, tokens=5, llm_calls=5),
            )
        )
        runner, _ = self._runner(generator=_summarise_llm())
        report = await runner.run(spec, self.tenant_id, principal=_principal(self.tenant_id))

        self.assertEqual(report.status, "budget_blocked")
        self.assertTrue(any(c.reason == "budget_blocked" for c in report.cases))
        persisted = self.store.latest_sandbox_run(self.tenant_id, spec.name, spec.version)
        self.assertEqual(persisted.status, "budget_blocked")

    async def test_sandbox_smoke_latency_and_cost_report(self):
        # #8 load/latency smoke (fake executors): a 3-case sandbox run
        # completes well inside a generous bound and the persisted
        # report carries the cost fields (tier class + token totals).
        import time

        spec = self._sandbox_spec(_spec("qa_retrieval", "support_qa"))
        runner, _registry = self._runner()
        started = time.perf_counter()
        report = await runner.run(spec, self.tenant_id, principal=_principal(self.tenant_id))
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 10.0)
        self.assertEqual(report.cost_class, spec.model_tier)
        self.assertGreaterEqual(report.latency_ms, 0)
        persisted = self.store.latest_sandbox_run(self.tenant_id, spec.name, spec.version)
        self.assertEqual(persisted.report["cost_class"], spec.model_tier)
        self.assertIn("tokens_in", persisted.report["totals"])
        self.assertIn("tokens_out", persisted.report["totals"])
        self.assertTrue(all(c.latency_ms >= 0 for c in report.cases))

    async def test_sandbox_compilation_is_evicted_after_run(self):
        spec = self._sandbox_spec(_spec("qa_retrieval", "support_qa"))
        runner, registry = self._runner()
        await runner.run(spec, self.tenant_id, principal=_principal(self.tenant_id))
        with self.assertRaises(TaskExecutionError) as caught:
            await registry.execute(
                AgentInvokeTask(
                    task_type="agent_invoke",
                    agent_name=spec.name,
                    agent_version=spec.version,
                    input={"query": "When does the project end?"},
                ),
                principal=_principal(self.tenant_id),
            )
        self.assertEqual(caught.exception.status_code, 404)


class PublishGateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = AgentRegistryStore(Path(self._tmp.name) / "agents.sqlite3")
        self.store.init_db()
        self.tenant_id = "tenant-a"

    def tearDown(self):
        self._tmp.cleanup()

    def _to_sandbox(self, spec, created_by="creator-1"):
        self.store.create_version(self.tenant_id, spec, created_by=created_by)
        self.store.transition(
            self.tenant_id, spec.name, spec.version, AgentStatus.VALIDATING, actor=created_by
        )
        return self.store.transition(
            self.tenant_id, spec.name, spec.version, AgentStatus.SANDBOX, actor=created_by
        ).spec

    async def test_gate_requires_passed_sandbox_for_checksum(self):
        sandbox_spec = self._to_sandbox(_spec("qa_retrieval", "support_qa"))

        # No sandbox evidence yet: gate blocks.
        with self.assertRaises(AgentSpecError):
            self.store.transition(
                self.tenant_id,
                "support_qa",
                "1.0.0",
                AgentStatus.PENDING_APPROVAL,
                actor="approver-2",
            )

        registry = build_task_registry(
            SimpleNamespace(generator_llm=_llm("{}"), critic_llm=SimpleNamespace()),
            QueryAwareGraph(),
            QueryAwareRetrieval(),
        )
        runner = SandboxRunner(registry, store=self.store)
        report = await runner.run(
            sandbox_spec, self.tenant_id, principal=_principal(self.tenant_id)
        )
        self.assertEqual(report.status, "passed")

        record = self.store.transition(
            self.tenant_id,
            "support_qa",
            "1.0.0",
            AgentStatus.PENDING_APPROVAL,
            actor="approver-2",
        )
        self.assertEqual(record.status, AgentStatus.PENDING_APPROVAL)

    async def test_failed_sandbox_blocks_gate(self):
        self._to_sandbox(
            _spec("qa_retrieval", "support_qa", evaluation=_eval(answer_terms=("December",)))
        )
        spec = self.store.get_version(self.tenant_id, "support_qa", "1.0.0").spec
        registry = build_task_registry(
            SimpleNamespace(generator_llm=_llm("{}"), critic_llm=SimpleNamespace()),
            QueryAwareGraph(),
            QueryAwareRetrieval(),
        )
        runner = SandboxRunner(registry, store=self.store)
        report = await runner.run(spec, self.tenant_id, principal=_principal(self.tenant_id))
        self.assertEqual(report.status, "failed")

        with self.assertRaises(AgentSpecError):
            self.store.transition(
                self.tenant_id,
                "support_qa",
                "1.0.0",
                AgentStatus.PENDING_APPROVAL,
                actor="approver-2",
            )


if __name__ == "__main__":
    unittest.main()
