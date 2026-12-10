"""WorkerSpec contract + registry tests (Milestone 7 #1).

Contract-only item: no execution semantics yet, so these tests pin the
closed validation surface (enums, schemas, duplicates) and the
backward-compatible WorkflowStep worker reference.
"""

import unittest

from pydantic import BaseModel, ValidationError

from agentic_rag_platform.application.workflows import (
    TaskWorkflowRegistry,
    WorkflowMode,
    WorkflowStep,
)
from agentic_rag_platform.domain.workers import (
    BudgetClass,
    WorkerKind,
    WorkerRef,
    WorkerRegistry,
    WorkerSpec,
)


class _Input(BaseModel):
    query: str


class _Output(BaseModel):
    answer: str


async def _handler(payload: _Input) -> _Output:
    return _Output(answer=payload.query)


def _spec(**overrides) -> WorkerSpec:
    values = {
        "name": "retrieval",
        "version": "1.0.0",
        "kind": WorkerKind.HYBRID,
        "input_schema": _Input,
        "output_schema": _Output,
        "handler": _handler,
    }
    values.update(overrides)
    return WorkerSpec(**values)


class WorkerSpecContractTests(unittest.TestCase):
    def test_valid_spec_defaults(self):
        spec = _spec()
        self.assertEqual(spec.timeout_s, 30.0)
        self.assertEqual(spec.max_retries, 0)
        self.assertEqual(spec.budget_class, BudgetClass.NONE)
        self.assertFalse(spec.tenant_scoped)
        self.assertEqual(spec.ref, WorkerRef(name="retrieval", version="1.0.0"))
        self.assertEqual(spec.version_tuple, (1, 0, 0))

    def test_kind_and_budget_enums_are_closed(self):
        self.assertEqual({kind.value for kind in WorkerKind}, {"script", "model", "llm", "hybrid"})
        self.assertEqual({budget.value for budget in BudgetClass}, {"none", "tokens", "llm_calls"})
        with self.assertRaises(ValidationError):
            _spec(kind="agent")
        with self.assertRaises(ValidationError):
            _spec(budget_class="money")

    def test_non_pydantic_schemas_rejected(self):
        with self.assertRaises(ValidationError):
            _spec(input_schema=dict)
        with self.assertRaises(ValidationError):
            _spec(output_schema="not-a-schema")

    def test_non_callable_handler_rejected(self):
        with self.assertRaises(ValidationError):
            _spec(handler="not-callable")

    def test_name_and_version_patterns_closed(self):
        with self.assertRaises(ValidationError):
            _spec(name="Retrieval Service")
        with self.assertRaises(ValidationError):
            _spec(version="1.0")
        with self.assertRaises(ValidationError):
            WorkerRef(name="retrieval", version="latest")

    def test_unknown_fields_forbidden(self):
        with self.assertRaises(ValidationError):
            _spec(surprise=True)

    def test_governance_bounds_validated(self):
        with self.assertRaises(ValidationError):
            _spec(timeout_s=0)
        with self.assertRaises(ValidationError):
            _spec(max_retries=-1)


class WorkerRegistryTests(unittest.TestCase):
    def test_register_get_and_contains(self):
        registry = WorkerRegistry()
        spec = registry.register(_spec())
        self.assertIs(registry.get("retrieval", "1.0.0"), spec)
        self.assertIn(WorkerRef(name="retrieval", version="1.0.0"), registry)
        self.assertEqual(len(registry), 1)

    def test_duplicate_name_version_rejected(self):
        registry = WorkerRegistry()
        registry.register(_spec())
        with self.assertRaises(ValueError):
            registry.register(_spec(kind=WorkerKind.SCRIPT))
        # Same name at a different version coexists.
        registry.register(_spec(version="1.1.0"))
        self.assertEqual(len(registry), 2)

    def test_resolve_picks_highest_semver_numerically(self):
        registry = WorkerRegistry()
        registry.register(_spec(version="1.9.0"))
        registry.register(_spec(version="1.10.0"))
        registry.register(_spec(version="1.2.0"))
        self.assertEqual(registry.resolve("retrieval").version, "1.10.0")
        self.assertEqual(registry.resolve("retrieval", "1.2.0").version, "1.2.0")

    def test_unknown_worker_raises_key_error(self):
        registry = WorkerRegistry()
        with self.assertRaises(KeyError):
            registry.get("missing", "1.0.0")
        with self.assertRaises(KeyError):
            registry.resolve("missing")


class WorkflowStepWorkerRefTests(unittest.TestCase):
    def test_step_without_worker_ref_backward_compatible(self):
        step = WorkflowStep("retrieve", WorkflowMode.HYBRID)
        self.assertIsNone(step.worker)

    def test_worker_ref_does_not_change_mode_derivation(self):
        ref = WorkerRef(name="retrieval", version="1.0.0")
        steps = (
            WorkflowStep("retrieve", WorkflowMode.FUNCTION_ONLY, ref),
            WorkflowStep("generate", WorkflowMode.LLM_ONLY),
        )

        async def handler(_request):  # pragma: no cover - declaration only
            raise AssertionError("must not run")

        registry = TaskWorkflowRegistry()
        registry.register("retrieve_answer", WorkflowMode.HYBRID, handler, steps)

        # Derivation stays mode-based: FUNCTION_ONLY still mismatches.
        with self.assertRaises(ValueError):
            TaskWorkflowRegistry().register(
                "retrieve_answer", WorkflowMode.FUNCTION_ONLY, handler, steps
            )


if __name__ == "__main__":
    unittest.main()
