"""Worker execution governance (Milestone 11 #2).

Executes one `WorkerSpec` under governance: timeout (async directly,
sync via threadpool), bounded retries for timeout/connection-class
failures only, per-job budget checks, and a `worker.<name>` span
with duration/outcome/attempts and per-worker token-delta
attribution. Moved here from `domain.workers` (Milestone 7 #4) so
the domain module holds contracts only; `domain.workers.run_worker`
remains as a compatibility re-export delegating to this module.
"""

import asyncio
import inspect
import time
from typing import Any, Dict

from pydantic import BaseModel

from ..domain.workers import WorkerSpec, get_current_budget

_RETRY_BASE_SECONDS = 0.1
_TRANSIENT_TYPE_NAMES = {
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "TransportError",
}


def is_transient_error(error: BaseException) -> bool:
    """True only for timeout/connection-class failures worth retrying.

    Uses an explicit class-name set (which includes the httpx
    transport/timeout names) — deliberately not a module/suffix
    heuristic, which over-matched e.g. httpx.HTTPStatusError.
    Validation, evidence, and other deterministic failures (including
    TaskExecutionError) are never transient — same policy as the job
    worker today.
    """
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    return type(error).__name__ in _TRANSIENT_TYPE_NAMES


def _retry_delay(attempt: int) -> float:
    """Capped exponential backoff: 0.1s, 0.2s, 0.4s, ... at most 2.0s."""
    return min(_RETRY_BASE_SECONDS * (2 ** (attempt - 1)), 2.0)


async def run_worker(spec: WorkerSpec, payload: BaseModel) -> BaseModel:
    """Execute one worker under governance: timeout, bounded transient
    retries, and a `worker.<name>` span with duration/outcome/attempts
    and per-worker token-delta attribution (accumulator snapshot).

    Timeout enforcement applies to async handlers directly and to
    synchronous handlers via a threadpool (`asyncio.to_thread` +
    `wait_for`): on timeout the caller unblocks while the thread runs
    to completion in the background (threads are not cancellable).
    Exhausted transient failures re-raise the original error; mapping
    to HTTP-ish `TaskExecutionError` semantics happens at the
    workflow layer.
    Retry math note: enabling `max_retries` multiplies worst-case
    execution time by (retries + 1) — recompute the request-level
    timeout budget (PlatformSettings.worst_case_llm_seconds) before
    raising retries on shipped workers. All shipped workers currently
    declare 0 retries, so the budget is unchanged.
    """
    from ..observability.tracing import get_llm_usage, set_attributes, trace_span

    before = get_llm_usage()
    budget = get_current_budget()
    started = time.perf_counter()
    attempts = 0
    outcome = "success"
    error_type = ""
    with trace_span(
        f"worker.{spec.name}",
        {
            "worker.name": spec.name,
            "worker.version": spec.version,
            "worker.kind": spec.kind.value,
        },
    ) as span:
        try:
            while True:
                attempts += 1
                try:
                    if budget is not None:
                        budget.check_before(spec)
                    if inspect.iscoroutinefunction(spec.handler):
                        result = await asyncio.wait_for(
                            spec.handler(payload), timeout=spec.timeout_s
                        )
                    else:
                        result = await asyncio.wait_for(
                            asyncio.to_thread(spec.handler, payload), timeout=spec.timeout_s
                        )
                        if inspect.isawaitable(result):
                            result = await result
                    if not isinstance(result, spec.output_schema):
                        raise TypeError(
                            f"Worker {spec.name} returned {type(result).__name__}, "
                            f"expected {spec.output_schema.__name__}"
                        )
                    break
                except Exception as error:
                    if is_transient_error(error) and attempts <= spec.max_retries:
                        await asyncio.sleep(_retry_delay(attempts))
                        continue
                    outcome = "timeout" if isinstance(error, TimeoutError) else "error"
                    error_type = type(error).__name__
                    raise
        finally:
            after = get_llm_usage()
            tokens_in_delta = after["input_tokens"] - before["input_tokens"]
            tokens_out_delta = after["output_tokens"] - before["output_tokens"]
            llm_calls_delta = after.get("llm_calls", 0) - before.get("llm_calls", 0)
            if budget is not None:
                budget.record_usage(tokens_in_delta, tokens_out_delta, llm_calls_delta)
            attributes: Dict[str, Any] = {
                "worker.duration_ms": round((time.perf_counter() - started) * 1000, 3),
                "worker.outcome": outcome,
                "worker.attempts": attempts,
                "worker.tokens_in": tokens_in_delta,
                "worker.tokens_out": tokens_out_delta,
                "worker.llm_calls": llm_calls_delta,
            }
            if budget is not None:
                attributes["worker.budget_tokens_used"] = budget.tokens_used
                attributes["worker.budget_llm_calls_used"] = budget.llm_calls_used
            if error_type:
                attributes["worker.error_type"] = error_type
            set_attributes(span, attributes)
    return result
