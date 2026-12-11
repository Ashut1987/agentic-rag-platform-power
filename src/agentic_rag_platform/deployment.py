"""Shared deployment core facade for the accelerator golden path (Milestone 6 #3).

One Python implementation drives every operator entry point — the thin
`scripts/start-accelerator.ps1` / `.sh` wrappers, the onboard CLI (#2),
and the CI golden-path job — so provisioning logic exists exactly once.

Milestone 11 #3a split the implementations by cohesion into
`deployment_env` (env handling), `deployment_compose` (compose
provisioning + `start_accelerator`), `deployment_smoke` (smoke
client), and `deployment_ci` (CI golden path). This module is the
facade: it re-exports the full public surface and keeps the CLI
entry point, so `python -m agentic_rag_platform.deployment
ci-golden-path` and every existing import path keep working.
"""

import argparse
import sys
from pathlib import Path

from .deployment_ci import _ensure_ci_corpus, ci_golden_path
from .deployment_compose import (
    _compose_base,
    _exec_psql,
    _wait_http,
    apply_grants_and_rls,
    ensure_postgres,
    ingest_tenant,
    run_compose,
    seed_tenant,
    seed_user,
    start_accelerator,
    up_stack,
)
from .deployment_env import (
    DEFAULT_COMPOSE,
    LOCAL_MODEL_KEY_DEFAULT,
    POSTGRES_DEFAULT_PASSWORD,
    REPO_ROOT,
    SECRET_ENV_KEYS,
    DeploymentError,
    _dsn_password,
    build_effective_env,
    load_env_file,
    merge_process_secrets,
    probe_model_endpoint,
    validate_env,
)
from .deployment_smoke import _http_json, run_smoke

__all__ = [
    "DEFAULT_COMPOSE",
    "LOCAL_MODEL_KEY_DEFAULT",
    "POSTGRES_DEFAULT_PASSWORD",
    "REPO_ROOT",
    "SECRET_ENV_KEYS",
    "DeploymentError",
    "_compose_base",
    "_dsn_password",
    "_ensure_ci_corpus",
    "_exec_psql",
    "_http_json",
    "_wait_http",
    "apply_grants_and_rls",
    "build_effective_env",
    "ci_golden_path",
    "ensure_postgres",
    "ingest_tenant",
    "load_env_file",
    "main",
    "merge_process_secrets",
    "probe_model_endpoint",
    "run_compose",
    "run_smoke",
    "seed_tenant",
    "seed_user",
    "start_accelerator",
    "up_stack",
    "validate_env",
]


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
