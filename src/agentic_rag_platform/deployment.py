"""Shared deployment core for the accelerator golden path (Milestone 6 #3).

One Python implementation drives every operator entry point — the thin
`scripts/start-accelerator.ps1` / `.sh` wrappers, the onboard CLI (#2),
and the CI golden-path job — so provisioning logic exists exactly once.
Steps: validate/force the accelerator environment, start pgvector,
apply least-privilege roles, seed the tenant, ingest as owner, grant
runtime DML + RLS, start the stack, and (for smoke/CI) prove the
login -> tenant query -> async job -> telemetry -> cross-tenant
negative path against a fake OpenAI-compatible model endpoint.
"""

import argparse
import contextlib
import json
import os
import secrets
import shutil
import subprocess  # nosec B404 - compose orchestration
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPOSE = REPO_ROOT / "deploy" / "compose.yaml"
LOCAL_MODEL_KEY_DEFAULT = "local-token-bypass"
POSTGRES_DEFAULT_PASSWORD = "dev-only-change-me"  # pragma: allowlist secret  # nosec B105


class DeploymentError(RuntimeError):
    """Raised when a deployment step fails with an actionable message."""


# --------------------------------------------------------------------------
# Environment handling
# --------------------------------------------------------------------------


def load_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _dsn_password(dsn: str) -> str:
    parts = dsn.split("://", 1)
    if len(parts) != 2 or ":" not in parts[1] or "@" not in parts[1]:
        raise DeploymentError(
            "Could not parse a password from a DSN (expected postgresql://user:password@host/db)."  # pragma: allowlist secret
        )
    return parts[1].split(":", 1)[1].split("@", 1)[0]


SECRET_ENV_KEYS = (
    "AUTH_JWT_SECRET",
    "POSTGRES_PASSWORD",
    "POSTGRES_DSN",
    "POSTGRES_OWNER_DSN",
    "LOCAL_MODEL_API_KEY",
    "PINECONE_API_KEY",
)


def merge_process_secrets(values: Dict[str, str]) -> Dict[str, str]:
    """Overlay secret-bearing keys from the process environment.

    Lets CI/tests inject generated secrets without ever writing them to
    an env file on disk; explicit process env wins for secret keys only.
    """
    merged = dict(values)
    for key in SECRET_ENV_KEYS:
        if os.environ.get(key):
            merged[key] = os.environ[key]
    return merged


def build_effective_env(
    values: Dict[str, str], stake_env: Optional[Dict[str, str]] = None
) -> Tuple[Dict[str, str], List[str]]:
    """Precedence: stake-generated < explicit env-file values < forced topology.

    Platform hard constraints (config validation) always apply on top.
    """
    notes: List[str] = []
    effective: Dict[str, str] = dict(stake_env or {})
    for key, value in values.items():
        if value != "":
            effective[key] = value
    effective["DEPLOYMENT_PROFILE"] = "accelerator"
    effective["VECTOR_STORE"] = "pgvector"
    try:
        rate = int(effective.get("RATE_LIMIT_PER_MINUTE") or 0)
    except ValueError:
        rate = 0
    if rate <= 0:
        rate = 120
        notes.append(
            "RATE_LIMIT_PER_MINUTE unset/0; defaulting accelerator rate limiting to 120/min."
        )
    effective["RATE_LIMIT_PER_MINUTE"] = str(rate)
    if effective.get("RATE_LIMIT_STORE") in (None, "", "memory"):
        effective["RATE_LIMIT_STORE"] = "postgres"
        notes.append(
            "RATE_LIMIT_STORE unset/memory; defaulting to the shared postgres limiter store."
        )
    if effective.get("LOCAL_MODEL_API_KEY") in (None, "", LOCAL_MODEL_KEY_DEFAULT):
        raise DeploymentError(
            "Accelerator profile requires LOCAL_MODEL_API_KEY to be explicitly set to "
            "a non-default value in the env file (the demo default is refused)."
        )
    return effective, notes


def validate_env(effective: Dict[str, str]) -> Dict[str, str]:
    """Validate the effective env the way scripts always have; return DSN facts."""
    auth_mode = effective.get("AUTH_MODE") or ""
    if not auth_mode or auth_mode == "disabled":
        raise DeploymentError(
            "Accelerator profile requires AUTH_MODE != disabled (local, oidc, api_key, or hybrid)."
        )
    if auth_mode in {"local", "hybrid"} and len(effective.get("AUTH_JWT_SECRET") or "") < 32:
        raise DeploymentError(
            "AUTH_JWT_SECRET must be at least 32 characters for local/hybrid auth modes."
        )
    owner_dsn = effective.get("POSTGRES_OWNER_DSN") or ""
    app_dsn = effective.get("POSTGRES_DSN") or ""
    if not owner_dsn or not app_dsn:
        raise DeploymentError(
            "Set POSTGRES_OWNER_DSN (ingest/provisioning) and POSTGRES_DSN (runtime rag_app) in the env file."
        )
    postgres_password = effective.get("POSTGRES_PASSWORD") or ""
    if not postgres_password or postgres_password == POSTGRES_DEFAULT_PASSWORD:
        raise DeploymentError(
            "Refusing to start with an unset or default (dev-only-change-me) Postgres password."
        )
    owner_password = _dsn_password(owner_dsn)
    app_password = _dsn_password(app_dsn)
    if POSTGRES_DEFAULT_PASSWORD in {owner_password, app_password}:
        raise DeploymentError(
            "Refusing to start: a POSTGRES_DSN/POSTGRES_OWNER_DSN password is the "
            "dev-only-change-me default. Set strong passwords in the env file."
        )
    return {
        "owner_dsn": owner_dsn,
        "app_dsn": app_dsn,
        "owner_password": owner_password,
        "app_password": app_password,
        "postgres_db": effective.get("POSTGRES_DB") or "agentic_rag",
        "auth_mode": auth_mode,
    }


def probe_model_endpoint(base_url: str) -> None:
    probe = base_url.replace("host.docker.internal", "127.0.0.1").rstrip("/")
    try:
        with urllib.request.urlopen(f"{probe}/models", timeout=5) as response:  # nosec B310 - operator-configured local endpoint
            response.read(64)
    except Exception as error:  # noqa: BLE001 - probe failure is the signal
        raise DeploymentError(
            f"Model endpoint not reachable at {probe}. Start the model server first "
            "(host llama-server, or scripts/fake_model_server.py for CI/smoke)."
        ) from error


# --------------------------------------------------------------------------
# Compose subprocess helpers
# --------------------------------------------------------------------------


def _compose_base(env_file: Path, compose_file: Path) -> List[str]:
    return [
        "docker",
        "compose",
        "--env-file",
        str(env_file),
        "-f",
        str(compose_file),
        "--profile",
        "accelerator",
    ]


def run_compose(
    args: List[str],
    *,
    env_file: Path,
    compose_file: Path,
    env: Dict[str, str],
    check: bool = True,
    capture: bool = False,
    input_text: Optional[str] = None,
) -> subprocess.CompletedProcess:
    merged_env = {**os.environ, **env}
    result = subprocess.run(  # nosec B603 - operator compose args, no shell
        [*_compose_base(env_file, compose_file), *args],
        env=merged_env,
        capture_output=capture,
        input=input_text,
        text=True,
        check=False,
    )
    if check and result.returncode != 0:
        tail = ""
        if capture and result.stderr:
            tail = "\n".join(result.stderr.splitlines()[-5:])
        raise DeploymentError(
            f"docker compose {' '.join(args[:2])} failed (exit {result.returncode}). {tail}".strip()
        )
    return result


def _exec_psql(env_file, compose_file, env, db, sql_file=None, sql=None, variables=None):
    args = ["exec", "-T", "postgres", "psql", "-q", "-U", "postgres", "-d", db]
    if sql is not None:
        args += ["-c", sql]
    for key, value in (variables or {}).items():
        args += ["-v", f"{key}={value}"]
    input_text = Path(sql_file).read_text(encoding="utf-8") if sql_file else None
    return run_compose(
        args, env_file=env_file, compose_file=compose_file, env=env, input_text=input_text
    )


def seed_tenant(
    env_file,
    compose_file,
    env,
    slug: str,
    *,
    stake_preset: Optional[str] = None,
    data_classification: Optional[str] = None,
    retention_days: Optional[int] = None,
) -> None:
    listed = run_compose(
        ["run", "--rm", "api", "agentic-rag-auth", "list-tenants"],
        env_file=env_file,
        compose_file=compose_file,
        env=env,
        capture=True,
    )
    existing = {line.split("\t")[0].strip() for line in listed.stdout.splitlines()}
    if slug in existing:
        print(f"Tenant '{slug}' already exists.")
        return
    print(f"Tenant '{slug}' not found; creating it...")
    create_args = [
        "run",
        "--rm",
        "api",
        "agentic-rag-auth",
        "create-tenant",
        "--slug",
        slug,
        "--name",
        slug,
    ]
    if stake_preset:
        create_args += ["--stake-preset", stake_preset]
    if data_classification:
        create_args += ["--classification", data_classification]
    if retention_days is not None:
        create_args += ["--retention-days", str(retention_days)]
    run_compose(
        create_args,
        env_file=env_file,
        compose_file=compose_file,
        env=env,
    )


def seed_user(env_file, compose_file, env, email, password, tenant_slug, role) -> None:
    listed = run_compose(
        ["run", "--rm", "api", "agentic-rag-auth", "list-users"],
        env_file=env_file,
        compose_file=compose_file,
        env=env,
        capture=True,
    )
    if email in listed.stdout:
        print(f"User {email} already exists; skipping.")
        return
    run_compose(
        [
            "run",
            "--rm",
            "api",
            "agentic-rag-auth",
            "create-user",
            "--email",
            email,
            "--password",
            password,
            "--tenant-slug",
            tenant_slug,
            "--role",
            role,
        ],
        env_file=env_file,
        compose_file=compose_file,
        env=env,
    )


def ingest_tenant(env_file, compose_file, env, owner_dsn: str, slug: str) -> None:
    run_compose(
        [
            "run",
            "--rm",
            "-e",
            f"POSTGRES_DSN={owner_dsn}",
            "api",
            "agentic-rag-ingest",
            "--tenant-slug",
            slug,
        ],
        env_file=env_file,
        compose_file=compose_file,
        env=env,
    )


def _wait_http(url: str, attempts: int = 60, delay: float = 2.0) -> bool:
    for _ in range(attempts):
        healthy = False
        try:
            with urllib.request.urlopen(url, timeout=3) as response:  # nosec B310 - operator local probe
                healthy = response.status == 200
        except Exception:  # noqa: BLE001 - readiness probe, keep waiting
            healthy = False
        if healthy:
            return True
        time.sleep(delay)
    return False


def ensure_postgres(env_file, compose_file, effective, facts) -> None:
    """Start pgvector, wait for readiness, converge least-privilege roles."""
    print("Starting Postgres (accelerator profile)...")
    run_compose(
        ["up", "-d", "postgres"], env_file=env_file, compose_file=compose_file, env=effective
    )
    print("Waiting for Postgres...")
    ready = False
    for _ in range(60):
        result = run_compose(
            ["exec", "-T", "postgres", "pg_isready", "-U", "postgres", "-d", facts["postgres_db"]],
            env_file=env_file,
            compose_file=compose_file,
            env=effective,
            check=False,
            capture=True,
        )
        if result.returncode == 0:
            ready = True
            break
        time.sleep(2)
    if not ready:
        raise DeploymentError(
            "Postgres did not become ready within 120s. Check compose logs for postgres."
        )
    print("Applying least-privilege roles (postgres-init.sql)...")
    _exec_psql(
        env_file,
        compose_file,
        effective,
        facts["postgres_db"],
        sql_file=REPO_ROOT / "deploy" / "postgres-init.sql",
        variables={
            "owner_password": facts["owner_password"],
            "app_password": facts["app_password"],
        },
    )


def apply_grants_and_rls(env_file, compose_file, effective, facts) -> None:
    print("Granting runtime DML + applying RLS...")
    _exec_psql(
        env_file,
        compose_file,
        effective,
        facts["postgres_db"],
        sql="GRANT SELECT, INSERT, UPDATE, DELETE ON document_chunks TO rag_app;",
    )
    _exec_psql(
        env_file,
        compose_file,
        effective,
        facts["postgres_db"],
        sql_file=REPO_ROOT / "deploy" / "postgres-rls.sql",
    )


def up_stack(env_file, compose_file, effective, build: bool = False) -> Dict[str, Any]:
    print("Starting accelerator stack (api, ui, worker, postgres)...")
    up_args = ["up", "-d"] + (["--build"] if build else [])
    run_compose(up_args, env_file=env_file, compose_file=compose_file, env=effective)
    print("Waiting for API health...")
    healthy = _wait_http("http://127.0.0.1:8000/health")
    run_compose(["ps"], env_file=env_file, compose_file=compose_file, env=effective, check=False)
    readiness: Dict[str, Any] = {}
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/ready", timeout=30) as response:  # nosec B310 - operator-configured local endpoint
            readiness = json.loads(response.read().decode("utf-8"))
    except Exception as error:  # noqa: BLE001 - readiness is advisory here
        print(f"WARNING: API started but /ready did not pass yet ({error}). Check compose logs.")
    print(f"API readiness: {json.dumps(readiness)}")
    return {"healthy": healthy, "ready": readiness}


# --------------------------------------------------------------------------
# start-accelerator (shared core behind the .ps1/.sh wrappers)
# --------------------------------------------------------------------------


def start_accelerator(
    *,
    env_file: Path = REPO_ROOT / ".env",
    compose_file: Path = DEFAULT_COMPOSE,
    tenant_slug: str = "acme",
    build: bool = False,
    skip_ingest: bool = False,
    stake_env: Optional[Dict[str, str]] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    if not env_file.exists():
        raise DeploymentError(
            f"Env file {env_file} not found. Copy .env.example to .env and set "
            "AUTH_MODE/AUTH_JWT_SECRET/POSTGRES_* values, then rerun."
        )
    values = merge_process_secrets(load_env_file(env_file))
    effective, notes = build_effective_env(values, stake_env)
    effective.update(extra_env or {})
    facts = validate_env(effective)
    for note in notes:
        print(note)
    print(
        "Forcing accelerator topology: DEPLOYMENT_PROFILE=accelerator VECTOR_STORE=pgvector "
        f"RATE_LIMIT_PER_MINUTE={effective['RATE_LIMIT_PER_MINUTE']} "
        f"RATE_LIMIT_STORE={effective['RATE_LIMIT_STORE']}"
    )
    probe_model_endpoint(
        effective.get("LOCAL_MODEL_BASE_URL", "http://host.docker.internal:11435/v1")
    )

    if build:
        print("Building accelerator images...")
        run_compose(["build"], env_file=env_file, compose_file=compose_file, env=effective)

    ensure_postgres(env_file, compose_file, effective, facts)

    print(f"Ensuring tenant '{tenant_slug}' exists...")
    seed_tenant(env_file, compose_file, effective, tenant_slug)

    if not skip_ingest:
        print(f"Ingesting tenant '{tenant_slug}' corpus as rag_owner...")
        ingest_tenant(env_file, compose_file, effective, facts["owner_dsn"], tenant_slug)

    apply_grants_and_rls(env_file, compose_file, effective, facts)
    result = up_stack(env_file, compose_file, effective, build=build)
    return {**result, "effective_env": effective}


# --------------------------------------------------------------------------
# Smoke client (shared by smoke-accelerator.ps1/.sh and the CI job)
# --------------------------------------------------------------------------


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


# --------------------------------------------------------------------------
# CI golden path (fake model, ephemeral secrets, no host llama-server)
# --------------------------------------------------------------------------


def _ensure_ci_corpus(root: Path = REPO_ROOT) -> None:
    """CI checkouts have no data_source/ (git-ignored local corpus).

    When no supported document exists under data_source/, copy the tracked
    synthetic CI fixture corpus in so ingest has something to index. A
    developer's real local corpus is never touched.
    """
    data_dir = root / "data_source"
    supported = {".txt", ".pdf", ".docx"}
    if data_dir.exists() and any(
        p.is_file() and p.suffix.lower() in supported for p in data_dir.rglob("*")
    ):
        return
    fixture = root / "tests" / "fixtures" / "ci-corpus" / "sample-corpus" / "employee-handbook.txt"
    target = data_dir / "sample-corpus" / "employee-handbook.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fixture, target)
    print(f"No local corpus under {data_dir}; copied CI fixture corpus to {target}")


def ci_golden_path(*, compose_file: Path = DEFAULT_COMPOSE) -> Dict[str, Any]:
    _ensure_ci_corpus()
    tmp = Path(tempfile.mkdtemp(prefix="agentic-rag-ci-"))
    env_file = tmp / ".env.ci-accelerator"
    jwt_secret = secrets.token_hex(32)
    owner_pw = secrets.token_hex(16)
    app_pw = secrets.token_hex(16)
    super_pw = secrets.token_hex(16)
    acme_pw = secrets.token_urlsafe(14)
    globex_pw = secrets.token_urlsafe(14)
    model_key = "ci-fake-" + secrets.token_hex(8)
    fake_port = 11436
    # Secrets live only in the process environment (merged over the env
    # file by merge_process_secrets); the file on disk carries public
    # wiring only and is safe to leave in the CI workspace.
    secret_values = {
        "POSTGRES_DSN": f"postgresql://rag_app:{app_pw}@postgres:5432/agentic_rag",
        "POSTGRES_OWNER_DSN": f"postgresql://rag_owner:{owner_pw}@postgres:5432/agentic_rag",
        "POSTGRES_PASSWORD": super_pw,
        "AUTH_JWT_SECRET": jwt_secret,
        "LOCAL_MODEL_API_KEY": model_key,
    }
    public_values = {
        "VECTOR_STORE": "pgvector",
        "POSTGRES_DB": "agentic_rag",
        "AUTH_MODE": "local",
        "DEPLOYMENT_PROFILE": "accelerator",
        "RATE_LIMIT_PER_MINUTE": "120",
        "RATE_LIMIT_STORE": "postgres",
        "JOB_PAYLOAD_RETENTION_DAYS": "7",
        "LOCAL_MODEL_BASE_URL": f"http://host.docker.internal:{fake_port}/v1",
        "GENERATOR_MODEL": "fake-model",
        "CRITIC_MODEL": "fake-model",
        "LLM_TIMEOUT_SECONDS": "60",
        "CRITIC_TIMEOUT_SECONDS": "15",
        "REQUEST_TIMEOUT_SECONDS": "300",
        "MAX_QUERY_REWRITES": "0",
        "RETRIEVAL_PROFILE": "bootstrap-general",
    }
    _previous_secrets = {key: os.environ.get(key) for key in secret_values}
    os.environ.update(secret_values)
    serialized_env = "".join(f"{key}={value}\n" for key, value in public_values.items())
    env_file.write_text(serialized_env, encoding="utf-8")
    # Ephemeral compose project: fresh volumes every run, so seeded users,
    # role passwords, and corpora are exactly the generated ones (this is
    # what a fresh GitHub runner gets, and keeps local dev volumes intact).
    project_env = {"COMPOSE_PROJECT_NAME": f"agentic-rag-ci-{secrets.token_hex(4)}"}
    fake_script = REPO_ROOT / "scripts" / "fake_model_server.py"
    fake = subprocess.Popen(  # nosec B603 - fixed fake-server argv, no shell
        [sys.executable, str(fake_script), "--port", str(fake_port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        if not _wait_http(f"http://127.0.0.1:{fake_port}/v1/models", attempts=30, delay=1.0):
            raise DeploymentError("fake model server did not become ready")
        start_accelerator(
            env_file=env_file,
            compose_file=compose_file,
            tenant_slug="acme",
            build=True,
            extra_env=project_env,
        )
        effective, _ = build_effective_env(merge_process_secrets(load_env_file(env_file)))
        effective.update(project_env)
        seed_tenant(env_file, compose_file, effective, "globex")
        seed_user(env_file, compose_file, effective, "owner@acme.test", acme_pw, "acme", "owner")
        seed_user(
            env_file, compose_file, effective, "owner@globex.test", globex_pw, "globex", "owner"
        )
        return run_smoke(
            acme_email="owner@acme.test",
            acme_password=acme_pw,
            globex_email="owner@globex.test",
            globex_password=globex_pw,
            job_timeout_seconds=600,
            poison_check=True,
        )
    except Exception:
        print("--- compose logs (api/worker/postgres, tail 120) ---")
        run_compose(
            ["logs", "--tail", "120", "api", "worker", "postgres"],
            env_file=env_file,
            compose_file=compose_file,
            env=project_env,
            check=False,
        )
        raise
    finally:
        fake.terminate()
        for key, previous in _previous_secrets.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        with contextlib.suppress(Exception):
            # -v is safe here: the project is ephemeral and uniquely named.
            run_compose(
                ["down", "-v"],
                env_file=env_file,
                compose_file=compose_file,
                env=project_env,
                check=False,
            )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Accelerator deployment core (shared by scripts/CI/onboard)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start-accelerator", help="Provision and start the accelerator stack")
    p_start.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    p_start.add_argument("--compose-file", default=str(DEFAULT_COMPOSE))
    p_start.add_argument("--tenant-slug", default="acme")
    p_start.add_argument("--build", action="store_true")
    p_start.add_argument("--skip-ingest", action="store_true")
    p_start.add_argument(
        "--stake-file", default=None, help="Optional stake profile YAML (Milestone 6 #1)"
    )

    p_smoke = sub.add_parser("smoke", help="Run the accelerator golden-path smoke client")
    p_smoke.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_smoke.add_argument("--acme-email", required=True)
    p_smoke.add_argument("--acme-password", required=True)
    p_smoke.add_argument("--globex-email", required=True)
    p_smoke.add_argument("--globex-password", required=True)
    p_smoke.add_argument("--job-timeout-seconds", type=int, default=300)
    p_smoke.add_argument(
        "--poison-check",
        action="store_true",
        help="Also verify dead-letter + events (requires the fake model fixture)",
    )

    p_ci = sub.add_parser(
        "ci-golden-path", help="End-to-end CI golden path with the fake model fixture"
    )
    p_ci.add_argument("--compose-file", default=str(DEFAULT_COMPOSE))

    args = parser.parse_args()
    try:
        if args.command == "start-accelerator":
            stake_env = None
            if args.stake_file:
                from .stake_profile import stake_file_to_env  # Milestone 6 #1

                stake_env = stake_file_to_env(Path(args.stake_file))
            start_accelerator(
                env_file=Path(args.env_file),
                compose_file=Path(args.compose_file),
                tenant_slug=args.tenant_slug,
                build=args.build,
                skip_ingest=args.skip_ingest,
                stake_env=stake_env,
            )
        elif args.command == "smoke":
            run_smoke(
                base_url=args.base_url,
                acme_email=args.acme_email,
                acme_password=args.acme_password,
                globex_email=args.globex_email,
                globex_password=args.globex_password,
                job_timeout_seconds=args.job_timeout_seconds,
                poison_check=args.poison_check,
            )
        elif args.command == "ci-golden-path":
            ci_golden_path(compose_file=Path(args.compose_file))
    except DeploymentError as error:
        print(f"deployment failed: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
