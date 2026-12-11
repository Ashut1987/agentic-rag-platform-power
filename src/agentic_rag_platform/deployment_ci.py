"""CI golden path (Milestone 11 #3a split).

Extracted verbatim from the former monolithic `deployment.py`;
`agentic_rag_platform.deployment` re-exports this surface (facade).
Drives the end-to-end CI job against the fake model fixture with an
ephemeral compose project and process-env-only secrets.
"""

import contextlib
import os
import secrets
import shutil
import subprocess  # nosec B404 - fake model fixture process
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

from .deployment_compose import (
    _wait_http,
    run_compose,
    seed_tenant,
    seed_user,
    start_accelerator,
)
from .deployment_env import (
    DEFAULT_COMPOSE,
    REPO_ROOT,
    DeploymentError,
    build_effective_env,
    load_env_file,
    merge_process_secrets,
)
from .deployment_smoke import run_smoke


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
