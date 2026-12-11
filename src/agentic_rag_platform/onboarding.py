"""`agentic-rag-onboard` facade (Milestone 11 #3b split).

Host-run orchestrator over the shared deployment core: validate env ->
provision Postgres -> seed tenant -> fingerprint corpus -> recommend
profile -> HUMAN APPROVAL -> ingest as owner -> start stack -> seed
owners -> evaluate (offline gate) -> smoke -> redacted evidence pack.

Deliberate design constraints (from the Milestone 6 review):
- Host-run Python orchestrating Docker Compose. In-container execution
  via a mounted Docker socket is rejected (socket ≈ root).
- Approval is a real gate: without `--approve` (or a prior approval in
  the resumable ledger) the run stops after the recommendation and
  exits 3. "One command" never silently auto-deploys a profile delta.
- Resumable ledger in the work dir records completed stages; reruns
  skip them.
- The evidence pack is redacted by construction (posture keys only,
  never secret values) and verified before writing.

Milestone 11 #3b split the implementations by cohesion into
`onboarding_stages` (config/ledger/stages) and `onboarding_evidence`
(evidence pack). This module is the facade: it re-exports the full
surface and keeps `run_onboard` + the `agentic-rag-onboard` CLI
entry point (`main`), so existing imports and commands keep working.
"""

import argparse
import contextlib
import sys
from pathlib import Path
from typing import Any, Dict

from . import deployment
from .config import ConfigurationError
from .onboarding_stages import (
    STAGES,
    ApprovalRequired,
    Ledger,
    OnboardConfig,
    OnboardError,
    OnboardRun,
)

__all__ = [
    "STAGES",
    "ApprovalRequired",
    "Ledger",
    "OnboardConfig",
    "OnboardError",
    "OnboardRun",
    "main",
    "run_onboard",
]


def run_onboard(config: OnboardConfig) -> Dict[str, Any]:
    ledger = Ledger(config.work_dir / "onboard-ledger.json", resume=config.resume)
    if not config.resume:
        # Fresh start: clear any previous ledger file.
        with contextlib.suppress(FileNotFoundError):
            (config.work_dir / "onboard-ledger.json").unlink()
        ledger = Ledger(config.work_dir / "onboard-ledger.json", resume=False)
    run = OnboardRun(config=config, ledger=ledger)
    return run.run()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-command client onboarding over the deployment core (operator-run)."
    )
    parser.add_argument("--env-file", default=str(deployment.REPO_ROOT / ".env"))
    parser.add_argument("--compose-file", default=str(deployment.DEFAULT_COMPOSE))
    parser.add_argument("--data-dir", default=str(deployment.REPO_ROOT / "data_source"))
    parser.add_argument("--tenant-slug", default="acme")
    parser.add_argument("--peer-tenant-slug", default="globex")
    parser.add_argument("--stake-file", default=None)
    parser.add_argument(
        "--stake-preset",
        default=None,
        choices=["private-pilot", "regulated-enterprise"],
        help="Stake preset persisted on the tenant at creation (Milestone 8 #1)",
    )
    parser.add_argument(
        "--classification",
        default=None,
        choices=["public", "internal", "confidential", "restricted"],
    )
    parser.add_argument("--retention-days", type=int, default=None)
    parser.add_argument("--requirement-file", default=None)
    parser.add_argument(
        "--golden-file",
        default=str(deployment.REPO_ROOT / "tests" / "fixtures" / "golden-set.json"),
    )
    parser.add_argument("--work-dir", default=str(deployment.REPO_ROOT / ".onboard"))
    parser.add_argument(
        "--approve", action="store_true", help="Approve the recommendation and continue"
    )
    parser.add_argument("--approved-by", default=None)
    parser.add_argument("--no-resume", action="store_true", help="Ignore/restart the ledger")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--owner-email", default="owner@acme.test")
    parser.add_argument("--owner-password", default="")
    parser.add_argument("--peer-email", default="owner@globex.test")
    parser.add_argument("--peer-password", default="")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--smoke-query", default="How many annual leave days, and max carry-forward?"
    )
    parser.add_argument("--smoke-source", default="sample-corpus/employee-handbook.txt")
    parser.add_argument("--smoke-expect", default="24")
    parser.add_argument("--fail-under-recall", type=float, default=None)
    args = parser.parse_args()

    config = OnboardConfig(
        env_file=Path(args.env_file),
        compose_file=Path(args.compose_file),
        data_dir=Path(args.data_dir),
        tenant_slug=args.tenant_slug,
        peer_tenant_slug=args.peer_tenant_slug,
        stake_file=Path(args.stake_file) if args.stake_file else None,
        stake_preset=args.stake_preset,
        data_classification=args.classification,
        retention_days=args.retention_days,
        requirement_file=Path(args.requirement_file) if args.requirement_file else None,
        golden_file=Path(args.golden_file),
        work_dir=Path(args.work_dir),
        approve=args.approve,
        approved_by=args.approved_by,
        resume=not args.no_resume,
        build=args.build,
        skip_smoke=args.skip_smoke,
        owner_email=args.owner_email,
        owner_password=args.owner_password,
        peer_email=args.peer_email,
        peer_password=args.peer_password,
        base_url=args.base_url,
        smoke_query=args.smoke_query,
        smoke_source=args.smoke_source,
        smoke_expect=args.smoke_expect,
        fail_under_recall=args.fail_under_recall,
    )
    try:
        result = run_onboard(config)
    except ApprovalRequired:
        print(
            "Onboarding stopped at the approval gate. Review recommendation.json in the "
            "work dir, then rerun with --approve.",
            file=sys.stderr,
        )
        sys.exit(3)
    except (deployment.DeploymentError, ConfigurationError) as error:
        print(f"onboarding failed: {error}", file=sys.stderr)
        sys.exit(1)
    print(f"Onboarding complete. Evidence pack: {result['evidence']}")


if __name__ == "__main__":
    main()
