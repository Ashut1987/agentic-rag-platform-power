"""Sandbox evaluation runner (Milestone 12 #5).

Compiles the draft in an isolated tenant-scoped sandbox context (a
dedicated workflow registry owned by the runner, compiled entries
evicted after each run), executes the spec's evaluation cases under a
hard sandbox
budget, and persists a per-version evidence report linked to the
spec checksum. The publish gate is strict (Phase 0 D6): the registry
transition to `pending_approval` requires the latest sandbox run for
that checksum to have passed (`storage.agents` enforcement).

Evidence handling follows the telemetry payload policy: raw answer
text is included only when payload logging is explicitly opted in;
otherwise cases carry an answer digest + length, citations, verifier
outcomes, latency, and token attribution.
"""

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from ..domain.agents import AgentSpec, EvalCase
from ..domain.tasks import AgentInvokeResult, AgentInvokeTask, TaskResponse
from ..domain.workers import (
    BudgetExceededError,
    JobBudgetContext,
    reset_current_budget,
    set_current_budget,
)
from ..observability.tracing import (
    _llm_usage_var,
    _payloads_enabled,
    get_llm_usage,
    reset_llm_usage,
)
from ..storage.agents import AgentRegistryStore
from .agents import CompiledAgentRegistry, compile_agent
from .workflows import TaskExecutionError

SANDBOX_MAX_TOKENS = 50_000
SANDBOX_MAX_LLM_CALLS = 20
SANDBOX_MAX_TIMEOUT_S = 1800.0

# Deterministic refusal detection over the template output text plus
# the graph's own insufficient-evidence phrasing (reject node /
# generator instruction in retrieval.graph).
_REFUSAL_PHRASES = (
    "don't have enough evidence",
    "do not have enough evidence",
    "not enough evidence",
    "insufficient evidence",
    "not found in the loaded",
    "no relevant information",
    "cannot be found in the",
    "unable to answer",
    "does not contain the answer",
)


@dataclass
class SandboxCaseResult:
    case_id: str
    expected_refusal: bool
    passed: bool
    refused: bool
    reason: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    llm_calls: int
    citation_count: int
    critic_passed: Optional[bool]
    answer_sha256: str = ""
    answer_length: int = 0
    answer: Optional[str] = None  # only when payload logging opted in

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "case_id": self.case_id,
            "expected_refusal": self.expected_refusal,
            "passed": self.passed,
            "refused": self.refused,
            "reason": self.reason,
            "latency_ms": self.latency_ms,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "llm_calls": self.llm_calls,
            "citation_count": self.citation_count,
            "critic_passed": self.critic_passed,
            "answer_sha256": self.answer_sha256,
            "answer_length": self.answer_length,
        }
        if self.answer is not None:
            data["answer"] = self.answer
        return data


@dataclass
class SandboxReport:
    run_id: str
    tenant_id: str
    name: str
    version: str
    checksum: str
    template_id: str
    model_tier: str
    cost_class: str
    status: str  # "passed" | "failed" | "budget_blocked"
    cases: List[SandboxCaseResult] = field(default_factory=list)

    @property
    def tokens_in(self) -> int:
        return sum(c.tokens_in for c in self.cases)

    @property
    def tokens_out(self) -> int:
        return sum(c.tokens_out for c in self.cases)

    @property
    def llm_calls(self) -> int:
        return sum(c.llm_calls for c in self.cases)

    @property
    def latency_ms(self) -> float:
        return round(sum(c.latency_ms for c in self.cases), 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "tenant_id": self.tenant_id,
            "agent": self.name,
            "version": self.version,
            "checksum": self.checksum,
            "template_id": self.template_id,
            "model_tier": self.model_tier,
            "cost_class": self.cost_class,
            "status": self.status,
            "totals": {
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
                "llm_calls": self.llm_calls,
                "latency_ms": self.latency_ms,
                "cases": len(self.cases),
                "cases_passed": sum(1 for c in self.cases if c.passed),
            },
            "cases": [c.to_dict() for c in self.cases],
        }


def _case_input(spec: AgentSpec, case: EvalCase) -> Dict[str, Any]:
    """Template invocation input for one evaluation case (query path)."""
    params = spec.prompt.parameters
    source = params.get("source") or (spec.sources[0] if spec.sources else None)
    payload: Dict[str, Any] = {"query": case.question}
    if source:
        payload["source"] = source
    if params.get("document_type"):
        payload["document_type"] = params["document_type"]
    if params.get("output_format"):
        payload["output_format"] = params["output_format"]
    return payload


def _response_text(spec: AgentSpec, response: TaskResponse) -> str:
    result = response.result
    if not isinstance(result, AgentInvokeResult):
        return ""
    value = result.value
    if spec.template_id == "extract_structured":
        values = value.get("values") or {}
        return " ".join(f"{k}: {v}" for k, v in values.items() if v)
    return str(value.get("answer") or value.get("summary") or "")


def _is_refusal(spec: AgentSpec, response: TaskResponse, text: str) -> bool:
    lowered = text.lower()
    if any(phrase in lowered for phrase in _REFUSAL_PHRASES):
        return True
    if any("insufficient evidence" in w.lower() for w in response.warnings):
        return True
    if spec.template_id == "extract_structured" and isinstance(response.result, AgentInvokeResult):
        values = (response.result.value or {}).get("values") or {}
        if values and all(not v for v in values.values()):
            return True
    return False


def _verdict(spec: AgentSpec, case: EvalCase, response: TaskResponse, refused: bool, text: str):
    """(passed, reason) for one executed case — thresholds per template."""
    if case.expected_refusal:
        return (True, "refused as expected") if refused else (False, "answered instead of refusing")
    if refused:
        return False, "refused an answerable case"
    if spec.guardrails.citation_required and not response.sources:
        return False, "missing citations"
    lowered = text.lower()
    missing = [term for term in case.expected_terms if term.lower() not in lowered]
    if missing:
        return False, "expected terms missing"
    if response.critic_passed is False:
        return False, "verifier failed"
    return True, "passed"


class SandboxRunner:
    """Runs evaluation cases against a compiled draft, in isolation.

    The workflow registry handed in must be a dedicated sandbox
    registry (compilation registers the agent_invoke dispatch into
    it); compiled registrations are evicted again after the run.
    """

    def __init__(self, workflow_registry: Any, *, store: AgentRegistryStore) -> None:
        self.workflow_registry = workflow_registry
        self.store = store
        # Persistent per-runner compiled registry: the workflow dispatch
        # binds to this instance on first compile, so reusing the runner
        # (and its workflow registry) across runs stays coherent. Each
        # run evicts its compiled entry when done.
        self._compiled_registry = CompiledAgentRegistry()

    def _run_budget(self, spec: AgentSpec, case_count: int) -> JobBudgetContext:
        token_cap = spec.budget.tokens or SANDBOX_MAX_TOKENS
        call_cap = spec.budget.llm_calls or SANDBOX_MAX_LLM_CALLS
        timeout_s = min(
            spec.budget.timeout_s * max(1, case_count) if spec.budget.timeout_s else 0,
            SANDBOX_MAX_TIMEOUT_S,
        )
        return JobBudgetContext(
            deadline=(datetime.now(timezone.utc) + timedelta(seconds=timeout_s))
            if timeout_s
            else None,
            token_budget=min(token_cap, SANDBOX_MAX_TOKENS),
            max_llm_calls=min(call_cap, SANDBOX_MAX_LLM_CALLS),
        )

    @staticmethod
    def _budget_exhausted(budget: JobBudgetContext) -> bool:
        if budget.deadline is not None and datetime.now(timezone.utc) > budget.deadline:
            return True
        if budget.token_budget is not None and budget.tokens_used >= budget.token_budget:
            return True
        if budget.max_llm_calls is not None and budget.llm_calls_used >= budget.max_llm_calls:
            return True
        return False

    async def run(self, spec: AgentSpec, tenant_id: str, *, principal: Any) -> SandboxReport:
        compiled_registry = self._compiled_registry
        compile_agent(
            spec,
            tenant_id,
            principal=principal,
            workflow_registry=self.workflow_registry,
            compiled_registry=compiled_registry,
        )
        report = SandboxReport(
            run_id=uuid.uuid4().hex,
            tenant_id=tenant_id,
            name=spec.name,
            version=spec.version,
            checksum=spec.checksum,
            template_id=spec.template_id,
            model_tier=spec.model_tier,
            cost_class=spec.model_tier,
            status="passed",
        )
        budget = self._run_budget(spec, len(spec.evaluation))
        budget_token = None
        usage_token = None
        try:
            budget_token = set_current_budget(budget)
            usage_token = reset_llm_usage()
            blocked = False
            for case in spec.evaluation:
                if blocked or self._budget_exhausted(budget):
                    report.cases.append(
                        SandboxCaseResult(
                            case_id=case.id,
                            expected_refusal=case.expected_refusal,
                            passed=False,
                            refused=False,
                            reason="budget_blocked",
                            latency_ms=0.0,
                            tokens_in=0,
                            tokens_out=0,
                            llm_calls=0,
                            citation_count=0,
                            critic_passed=None,
                        )
                    )
                    blocked = True
                    continue
                before = get_llm_usage()
                started = time.perf_counter()
                try:
                    response = await self.workflow_registry.execute(
                        AgentInvokeTask(
                            task_type="agent_invoke",
                            agent_name=spec.name,
                            agent_version=spec.version,
                            input=_case_input(spec, case),
                        ),
                        principal=principal,
                    )
                except BudgetExceededError:
                    report.cases.append(
                        SandboxCaseResult(
                            case_id=case.id,
                            expected_refusal=case.expected_refusal,
                            passed=False,
                            refused=False,
                            reason="budget_blocked",
                            latency_ms=round((time.perf_counter() - started) * 1000, 3),
                            tokens_in=0,
                            tokens_out=0,
                            llm_calls=0,
                            citation_count=0,
                            critic_passed=None,
                        )
                    )
                    blocked = True
                    continue
                except TaskExecutionError as error:
                    after = get_llm_usage()
                    latency = round((time.perf_counter() - started) * 1000, 3)
                    if error.status_code == 429:
                        reason = "budget_blocked"
                        blocked = True
                    else:
                        reason = f"execution failed ({error.status_code})"
                    report.cases.append(
                        SandboxCaseResult(
                            case_id=case.id,
                            expected_refusal=case.expected_refusal,
                            passed=False,
                            refused=False,
                            reason=reason,
                            latency_ms=latency,
                            tokens_in=after["input_tokens"] - before["input_tokens"],
                            tokens_out=after["output_tokens"] - before["output_tokens"],
                            llm_calls=after.get("llm_calls", 0) - before.get("llm_calls", 0),
                            citation_count=0,
                            critic_passed=None,
                        )
                    )
                    continue
                except TimeoutError:
                    report.cases.append(
                        SandboxCaseResult(
                            case_id=case.id,
                            expected_refusal=case.expected_refusal,
                            passed=False,
                            refused=False,
                            reason="timeout",
                            latency_ms=round((time.perf_counter() - started) * 1000, 3),
                            tokens_in=0,
                            tokens_out=0,
                            llm_calls=0,
                            citation_count=0,
                            critic_passed=None,
                        )
                    )
                    continue
                after = get_llm_usage()
                latency = round((time.perf_counter() - started) * 1000, 3)
                text = _response_text(spec, response)
                refused = _is_refusal(spec, response, text)
                passed, reason = _verdict(spec, case, response, refused, text)
                report.cases.append(
                    SandboxCaseResult(
                        case_id=case.id,
                        expected_refusal=case.expected_refusal,
                        passed=passed,
                        refused=refused,
                        reason=reason,
                        latency_ms=latency,
                        tokens_in=after["input_tokens"] - before["input_tokens"],
                        tokens_out=after["output_tokens"] - before["output_tokens"],
                        llm_calls=after.get("llm_calls", 0) - before.get("llm_calls", 0),
                        citation_count=len(response.sources),
                        critic_passed=response.critic_passed,
                        answer_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        answer_length=len(text),
                        answer=text[:2000] if _payloads_enabled() else None,
                    )
                )
            if blocked or any(c.reason == "budget_blocked" for c in report.cases):
                report.status = "budget_blocked"
            elif all(c.passed for c in report.cases) and report.cases:
                report.status = "passed"
            else:
                report.status = "failed"
        finally:
            if usage_token is not None:
                _llm_usage_var.reset(usage_token)
            if budget_token is not None:
                reset_current_budget(budget_token)
            compiled_registry.evict(tenant_id, spec.name, spec.version)
        self.store.record_sandbox_run(
            tenant_id,
            spec.name,
            spec.version,
            spec.checksum,
            report.status,
            report.to_dict(),
            run_id=report.run_id,
            actor=getattr(principal, "user_id", None),
        )
        return report
