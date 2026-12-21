"""Compose provisioning for the accelerator golden path (Milestone 11 #3a).

Extracted verbatim from the former monolithic `deployment.py`;
`agentic_rag_platform.deployment` re-exports this surface (facade).
Owns: docker compose subprocess helpers, tenant/user seeding,
ingest, Postgres/RLS provisioning, stack startup, and the shared
`start_accelerator` core behind the .ps1/.sh wrappers.
"""

import json
import os
import subprocess  # nosec B404 - compose orchestration
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from .deployment_env import (
    DEFAULT_COMPOSE,
    REPO_ROOT,
    DeploymentError,
    build_effective_env,
    load_env_file,
    merge_process_secrets,
    probe_model_endpoint,
    validate_env,
)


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
            # = form: generated passwords may start with '-' (urlsafe
            # alphabet), which argparse would misread as a new flag.
            f"--password={password}",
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
