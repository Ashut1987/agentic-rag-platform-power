"""Execution-layering regression test (Milestone 11 #2).

`run_worker` execution governance lives in the application layer
(`application.worker_execution`); `domain.workers` keeps delegating
compatibility wrappers so existing import paths work unchanged, and
the domain module must not import observability again.
"""

import unittest
from pathlib import Path

from pydantic import BaseModel

from agentic_rag_platform.application.worker_execution import (
    is_transient_error as impl_is_transient_error,
)
from agentic_rag_platform.application.worker_execution import (
    run_worker as impl_run_worker,
)
from agentic_rag_platform.domain.workers import (
    WorkerKind,
    WorkerSpec,
    _retry_delay,
    is_transient_error,
    run_worker,
)


class _In(BaseModel):
    text: str


class _Out(BaseModel):
    text: str


def _echo(payload: _In) -> _Out:
    return _Out(text=payload.text)


def _spec() -> WorkerSpec:
    return WorkerSpec(
        name="echo",
        version="1.0.0",
        kind=WorkerKind.SCRIPT,
        input_schema=_In,
        output_schema=_Out,
        handler=_echo,
    )


class WorkerExecutionLayeringTests(unittest.IsolatedAsyncioTestCase):
    async def test_both_import_paths_execute(self):
        payload = _In(text="hello")
        via_impl = await impl_run_worker(_spec(), payload)
        via_domain = await run_worker(_spec(), payload)
        self.assertEqual(via_impl, _Out(text="hello"))
        self.assertEqual(via_domain, via_impl)

    def test_domain_wrappers_delegate_classification(self):
        self.assertTrue(is_transient_error(TimeoutError("slow")))
        self.assertTrue(impl_is_transient_error(TimeoutError("slow")))
        self.assertFalse(is_transient_error(ValueError("bad")))
        self.assertEqual(_retry_delay(3), 0.4)

    def test_domain_module_has_no_observability_import(self):
        source = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "agentic_rag_platform"
            / "domain"
            / "workers.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("observability", source)


if __name__ == "__main__":
    unittest.main()
