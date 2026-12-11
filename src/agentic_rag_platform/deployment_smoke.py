"""Accelerator smoke client (Milestone 11 #3a split).

Extracted verbatim from the former monolithic `deployment.py`;
`agentic_rag_platform.deployment` re-exports this surface (facade).
Shared by smoke-accelerator.ps1/.sh and the CI golden-path job.
"""

import json
import secrets
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List

from .deployment_env import DeploymentError


def _http_json(method, url, headers=None, body=None, timeout=30):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310 - operator-configured local endpoint
            return response.status, json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw or "{}")
        except json.JSONDecodeError:
            payload = {"raw": raw}
        return error.code, payload


def run_smoke(
    *,
    base_url: str = "http://127.0.0.1:8000",
    acme_email: str,
    acme_password: str,
    globex_email: str,
    globex_password: str,
    job_timeout_seconds: int = 300,
    acme_slug: str = "acme",
    globex_slug: str = "globex",
    smoke_query: str = "How many annual leave days, and max carry-forward?",
    smoke_source: str = "sample-corpus/employee-handbook.txt",
    smoke_expect: str = "24",
    poison_check: bool = False,
) -> Dict[str, Any]:
    checks: List[str] = []

    def check(condition: bool, label: str) -> None:
        if not condition:
            raise DeploymentError(f"SMOKE FAILED: {label}")
        checks.append(label)
        print(f"PASS: {label}")

    def login(email, password):
        status, pair = _http_json(
            "POST", f"{base_url}/auth/login", body={"email": email, "password": password}
        )
        if status != 200 or not pair.get("access_token"):
            raise DeploymentError(f"login failed for {email} (HTTP {status})")
        return {"Authorization": f"Bearer {pair['access_token']}"}

    query_body = {"query": smoke_query}
    print(f"== Login (tenant {acme_slug}) ==")
    acme = {**login(acme_email, acme_password), "X-Tenant-Id": acme_slug}
    check(bool(acme["Authorization"]), f"{acme_slug} login issued access token")

    print("== Sync tenant-scoped query ==")
    status, answer = _http_json(
        "POST", f"{base_url}/api/v1/query", headers=acme, body=query_body, timeout=300
    )
    check(
        status == 200 and smoke_expect in str(answer.get("generation", "")),
        f"sync query answered from {acme_slug} corpus ({smoke_expect})",
    )

    print("== Async job via worker ==")
    job_body = {
        "task_type": "retrieve_answer",
        "query": query_body["query"],
        "source": smoke_source,
        "output_format": "json",
    }
    status, job = _http_json(
        "POST",
        f"{base_url}/api/v1/tasks/async",
        headers={**acme, "Idempotency-Key": f"smoke-accel-{secrets.token_hex(4)}"},
        body=job_body,
    )
    check(status == 202 and job.get("status") == "queued", f"async job queued (id={job.get('id')})")
    deadline = time.monotonic() + job_timeout_seconds
    while job.get("status") in {"queued", "running"}:
        if time.monotonic() > deadline:
            raise DeploymentError(f"SMOKE FAILED: job did not finish within {job_timeout_seconds}s")
        time.sleep(5)
        status, job = _http_json("GET", f"{base_url}/api/v1/jobs/{job['id']}", headers=acme)
    check(
        job.get("status") == "succeeded", f"worker completed job (attempts={job.get('attempts')})"
    )
    check(
        smoke_expect in json.dumps(job.get("result") or {}), "job result contains the cited answer"
    )

    print("== Tenant-scoped telemetry ==")
    status, summary = _http_json(
        "GET", f"{base_url}/api/v1/monitoring/summary?days=7", headers=acme
    )
    total = (summary.get("summary") or {}).get("total_requests") or 0
    check(status == 200 and total >= 1, f"monitoring summary has {acme_slug} telemetry rows")
    check(bool(summary.get("recent_requests")), f"recent requests listed for {acme_slug}")

    print(f"== Cross-tenant negatives ({globex_slug}) ==")
    globex = {**login(globex_email, globex_password), "X-Tenant-Id": globex_slug}
    status, _ = _http_json("GET", f"{base_url}/api/v1/jobs/{job['id']}", headers=globex)
    check(status == 404, f"{globex_slug} cannot read {acme_slug} job (HTTP 404)")
    status, globex_answer = _http_json(
        "POST", f"{base_url}/api/v1/query", headers=globex, body=query_body, timeout=300
    )
    sources = [s.get("source") for s in globex_answer.get("sources") or []]
    check(
        status == 200 and smoke_source not in sources,
        f"{globex_slug} query has no {acme_slug} corpus sources",
    )
    if poison_check:
        # Milestone 8 exit criterion: dead-letter + events demonstrated in
        # the (CI fake-model) smoke. The fake model 500s on the poison
        # marker, so the job exhausts retries and dead-letters.
        print("== Poison job dead-letters (fake-model smoke only) ==")
        status, poison = _http_json(
            "POST",
            f"{base_url}/api/v1/tasks/async",
            headers={**acme, "Idempotency-Key": f"smoke-poison-{secrets.token_hex(4)}"},
            body={
                "task_type": "retrieve_answer",
                "query": "poison-smoke this request must fail",
                "source": smoke_source,
                "output_format": "json",
            },
        )
        check(status == 202, f"poison job queued (id={poison.get('id')})")
        deadline = time.monotonic() + job_timeout_seconds
        while poison.get("status") in {"queued", "running"}:
            if time.monotonic() > deadline:
                raise DeploymentError("SMOKE FAILED: poison job did not dead-letter in time")
            time.sleep(5)
            status, poison = _http_json(
                "GET", f"{base_url}/api/v1/jobs/{poison['id']}", headers=acme
            )
        check(poison.get("status") == "dead_lettered", "poison job dead-lettered after retries")
        status, events = _http_json(
            "GET", f"{base_url}/api/v1/jobs/{poison['id']}/events", headers=acme
        )
        event_kinds = [e.get("event") for e in events] if isinstance(events, list) else []
        check(
            status == 200 and "dead_lettered" in event_kinds,
            "events endpoint shows the dead_lettered transition",
        )
        status, listed = _http_json(
            "GET", f"{base_url}/api/v1/jobs?status=dead_lettered", headers=acme
        )
        listed_ids = [row.get("id") for row in listed] if isinstance(listed, list) else []
        check(
            status == 200 and poison.get("id") in listed_ids,
            "jobs list filter finds the dead-lettered job",
        )

    print("\nSMOKE PASSED: accelerator golden path + tenant isolation verified.")
    return {"checks": checks, "job_id": job.get("id")}
