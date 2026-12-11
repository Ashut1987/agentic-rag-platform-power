"""Deployment environment handling (Milestone 11 #3a split).

Extracted verbatim from the former monolithic `deployment.py`;
`agentic_rag_platform.deployment` re-exports this surface (facade).
Owns: env-file loading, secret merge, forced-topology env building,
accelerator env validation, and the model-endpoint probe.
"""

import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMPOSE = REPO_ROOT / "deploy" / "compose.yaml"
LOCAL_MODEL_KEY_DEFAULT = "local-token-bypass"
POSTGRES_DEFAULT_PASSWORD = "dev-only-change-me"  # pragma: allowlist secret  # nosec B105


class DeploymentError(RuntimeError):
    """Raised when a deployment step fails with an actionable message."""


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
