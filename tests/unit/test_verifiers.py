"""Deterministic verifier worker tests (Milestone 9 #3):
normalize_source_keys, verdict_shape, and citation_verifier —
registered workers exercised by the existing workflows.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agentic_rag_platform.application.workers import (
    CitationVerifierInput,
    ComparisonGenerationInput,
    NormalizeSourceKeysInput,
    execute_worker,
    register_workflow_workers,
)
from agentic_rag_platform.domain.workers import WorkerRegistry, run_worker
from agentic_rag_platform.retrieval.graph_workers import (
    VerdictShapeInput,
    register_verdict_shape,
)


class NormalizeSourceKeysTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_normalizes_suffixed_and_wrapped_keys(self):
        registry = register_workflow_workers(SimpleNamespace())
        out = await execute_worker(
            registry,
            "normalize_source_keys",
            NormalizeSourceKeysInput(
                values={
                    "docs/a.txt#0": "alpha",
                    "docs/b.txt": {"b.txt": "beta"},
                },
                sources=["docs/a.txt", "docs/b.txt"],
            ),
        )
        self.assertEqual(out.normalized, {"docs/a.txt": "alpha", "docs/b.txt": "beta"})

    async def test_worker_returns_none_for_missing_source(self):
        registry = register_workflow_workers(SimpleNamespace())
        out = await execute_worker(
            registry,
            "normalize_source_keys",
            NormalizeSourceKeysInput(
                values={"docs/a.txt": "alpha"}, sources=["docs/a.txt", "docs/b.txt"]
            ),
        )
        self.assertIsNone(out.normalized)

    async def test_comparison_generation_exercises_normalize_worker(self):
        payload = {
            "summary": "s",
            "comparisons": [
                {
                    "criterion": "date",
                    "values": {"docs/a.txt#2": "2026", "docs/b.txt": "2027"},
                    "analysis": "b later",
                }
            ],
        }
        generator = SimpleNamespace(
            bind=lambda **_kw: SimpleNamespace(
                ainvoke=AsyncMock(return_value=SimpleNamespace(content=json.dumps(payload)))
            )
        )
        registry = register_workflow_workers(SimpleNamespace(generator_llm=generator))
        out = await execute_worker(
            registry,
            "comparison_generation",
            ComparisonGenerationInput(
                prompt="compare", sources=["docs/a.txt", "docs/b.txt"], criteria=["date"]
            ),
        )
        values = out.payload["comparisons"][0]["values"]
        self.assertEqual(values, {"docs/a.txt": "2026", "docs/b.txt": "2027"})


class VerdictShapeTests(unittest.IsolatedAsyncioTestCase):
    async def test_valid_verdict(self):
        registry = register_verdict_shape(WorkerRegistry())
        spec = registry.resolve("verdict_shape", "1.0.0")
        out = await run_worker(
            spec,
            VerdictShapeInput(
                raw_text='{"groundedness": true, "relevance": true, '
                '"insufficient_evidence": false, "unsupported_claims": []}'
            ),
        )
        self.assertTrue(out.valid)
        self.assertEqual(out.verdict["groundedness"], True)

    async def test_malformed_and_incomplete_are_invalid_not_raised(self):
        registry = register_verdict_shape(WorkerRegistry())
        spec = registry.resolve("verdict_shape", "1.0.0")
        for raw in ("not json", '{"groundedness": true}', ""):
            out = await run_worker(spec, VerdictShapeInput(raw_text=raw))
            self.assertFalse(out.valid, raw)
            self.assertIsNone(out.verdict)

    async def test_workflow_registry_also_registers_verdict_shape(self):
        registry = register_workflow_workers(SimpleNamespace())
        out = await execute_worker(registry, "verdict_shape", VerdictShapeInput(raw_text="garbage"))
        self.assertFalse(out.valid)


class CitationVerifierTests(unittest.IsolatedAsyncioTestCase):
    async def test_consistent_and_missing(self):
        registry = register_workflow_workers(SimpleNamespace())
        ok = await execute_worker(
            registry,
            "citation_verifier",
            CitationVerifierInput(
                cited_sources=["docs/a.txt", "docs/b.txt"],
                retrieved_sources=["docs/a.txt", "docs/b.txt", "docs/c.txt"],
            ),
        )
        self.assertTrue(ok.consistent)
        self.assertEqual(ok.missing_sources, [])

        bad = await execute_worker(
            registry,
            "citation_verifier",
            CitationVerifierInput(
                cited_sources=["docs/z.txt", "docs/a.txt", "docs/z.txt"],
                retrieved_sources=["docs/a.txt"],
            ),
        )
        self.assertFalse(bad.consistent)
        self.assertEqual(bad.missing_sources, ["docs/z.txt"])


if __name__ == "__main__":
    unittest.main()
