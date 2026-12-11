"""Re-export shim: the conformance kit ships in the kernel package
(`agentic_rag_platform.conformance`, Milestone 10 #1 decision). This
module keeps the in-repo `tests.conformance.workers` import path
working for existing consumers.
"""

from agentic_rag_platform.conformance import (
    EchoInput,
    EchoOutput,
    assert_retry_policy,
    assert_schema_round_trip,
    assert_tenant_context,
    assert_timeout_enforced,
    assert_worker_contract,
    dummy_llm_spec,
    dummy_script_spec,
)

__all__ = [
    "EchoInput",
    "EchoOutput",
    "assert_retry_policy",
    "assert_schema_round_trip",
    "assert_tenant_context",
    "assert_timeout_enforced",
    "assert_worker_contract",
    "dummy_llm_spec",
    "dummy_script_spec",
]
