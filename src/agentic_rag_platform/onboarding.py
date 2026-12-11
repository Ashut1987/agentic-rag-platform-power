"""`agentic-rag-onboard` — one-command client onboarding (Milestone 6 #2).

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
"""

import argparse
import contextlib
import json
import subprocess  # nosec B404 - git stamp only
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from . import deployment
from .config import ConfigurationError
from .profiling.fingerprint import profile_data_dir
from .profiling.models import ClientRequirement
from .profiling.selector import recommend_profile
from .stake_profile import stake_file_to_env

STAGES = [
    "validate",
    "postgres",
    "seed-tenant",
    "fingerprint",
    "approve",
    "ingest",
    "start-stack",
    "seed-users",
    "evaluate",
    "smoke",
    "evidence",
]


class ApprovalRequired(RuntimeError):
    """Raised when onboarding stops at the human approval gate (exit 3)."""


class OnboardError(deployment.DeploymentError):
    """Raised when an onboarding stage fails."""


@dataclass
class OnboardConfig:
    env_file: Path = deployment.REPO_ROOT / ".env"
    compose_file: Path = deployment.DEFAULT_COMPOSE
    data_dir: Path = deployment.REPO_ROOT / "data_source"
    tenant_slug: str = "acme"
    peer_tenant_slug: str = "globex"
    stake_file: Optional[Path] = None
    stake_preset: Optional[str] = None
    data_classification: Optional[str] = None
    retention_days: Optional[int] = None
    requirement_file: Optional[Path] = None
    golden_file: Path = deployment.REPO_ROOT / "tests" / "fixtures" / "golden-set.json"
    work_dir: Path = deployment.REPO_ROOT / ".onboard"
    approve: bool = False
    approved_by: Optional[str] = None
    resume: bool = True
    build: bool = False
    skip_smoke: bool = False
    owner_email: str = "owner@acme.test"
    owner_password: str = ""
    peer_email: str = "owner@globex.test"
    peer_password: str = ""
    base_url: str = "http://127.0.0.1:8000"
    smoke_query: str = "How many annual leave days, and max carry-forward?"
    smoke_source: str = "sample-corpus/employee-handbook.txt"
    smoke_expect: str = "24"
    fail_under_recall: Optional[float] = None


class Ledger:
    def __init__(self, path: Path, *, resume: bool) -> None:
        self.path = path
        self.data: Dict[str, Any] = {"stages": {}, "updated_at": None}
        if resume and path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("stages"), dict):
                    self.data = loaded
            except (OSError, json.JSONDecodeError):
                pass

    def completed(self, stage: str) -> bool:
        return (self.data.get("stages", {}).get(stage, {}) or {}).get("status") == "completed"

    def record(self, stage: str, status: str, detail: str = "") -> None:
        self.data.setdefault("stages", {})[stage] = {
            "status": status,
            "at": datetime.now(timezone.utc).isoformat(),
            "detail": detail,
        }
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")


@dataclass
class OnboardRun:
    config: OnboardConfig
    ledger: Ledger
    effective: Dict[str, str] = field(default_factory=dict)
    facts: Dict[str, Any] = field(default_factory=dict)
    recommendation: Dict[str, Any] = field(default_factory=dict)
    evaluation: Dict[str, Any] = field(default_factory=dict)
    smoke_checks: List[str] = field(default_factory=list)
    approved: bool = False

    # -- stage helpers ----------------------------------------------------

    def _stage(self, name: str, fn) -> None:
        if self.config.resume and self.ledger.completed(name):
            print(f"SKIP {name} (ledger: completed)")
            return
        try:
            detail = fn() or ""
        except ApprovalRequired:
            self.ledger.record(name, "pending", "awaiting human approval")
            raise
        except Exception as error:
            self.ledger.record(name, "failed", str(error)[:300])
            raise
        self.ledger.record(name, "completed", detail)

    # -- stages ------------------------------------------------------------

    def _validate(self) -> str:
        if not self.config.env_file.exists():
            raise OnboardError(f"env file not found: {self.config.env_file}")
        stake_env = stake_file_to_env(self.config.stake_file) if self.config.stake_file else None
        self.effective, notes = deployment.build_effective_env(
            deployment.merge_process_secrets(deployment.load_env_file(self.config.env_file)),
            stake_env,
        )
        self.facts = deployment.validate_env(self.effective)
        deployment.probe_model_endpoint(
            self.effective.get("LOCAL_MODEL_BASE_URL", "http://host.docker.internal:11435/v1")
        )
        for note in notes:
            print(note)
        return "env valid; accelerator topology forced"

    def _postgres(self) -> str:
        deployment.ensure_postgres(
            self.config.env_file, self.config.compose_file, self.effective, self.facts
        )
        return "postgres ready, roles converged"

    def _stake_preset_name(self) -> Optional[str]:
        if self.config.stake_preset:
            return self.config.stake_preset
        if self.config.stake_file:
            raw = yaml.safe_load(Path(self.config.stake_file).read_text(encoding="utf-8")) or {}
            if isinstance(raw, dict):
                return raw.get("preset")
        return None

    def _seed_tenant(self) -> str:
        deployment.seed_tenant(
            self.config.env_file,
            self.config.compose_file,
            self.effective,
            self.config.tenant_slug,
            stake_preset=self._stake_preset_name(),
            data_classification=self.config.data_classification,
            retention_days=self.config.retention_days,
        )
        return f"tenant {self.config.tenant_slug} seeded"

    def _fingerprint(self) -> str:
        requirement = ClientRequirement()
        if self.config.requirement_file:
            raw = yaml.safe_load(self.config.requirement_file.read_text(encoding="utf-8")) or {}
            requirement = ClientRequirement.model_validate(raw)
        fingerprint = profile_data_dir(Path(self.config.data_dir))
        recommendation = recommend_profile(fingerprint, requirement)
        self.recommendation = recommendation.model_dump()
        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        (self.config.work_dir / "recommendation.json").write_text(
            json.dumps(self.recommendation, indent=2, default=str), encoding="utf-8"
        )
        return f"archetype={self.recommendation.get('archetype')}"

    def _approve(self) -> str:
        if self.config.approve or self.ledger.completed("approve"):
            self.approved = True
            return f"approved by {self.config.approved_by or 'operator'}"
        raise ApprovalRequired(
            "Recommendation written to the work dir. Review it, then rerun with "
            "--approve (rerun resumes from the ledger)."
        )

    def _ingest(self) -> str:
        deployment.ingest_tenant(
            self.config.env_file,
            self.config.compose_file,
            self.effective,
            self.facts["owner_dsn"],
            self.config.tenant_slug,
        )
        return "corpus ingested as rag_owner"

    def _start_stack(self) -> str:
        deployment.apply_grants_and_rls(
            self.config.env_file, self.config.compose_file, self.effective, self.facts
        )
        result = deployment.up_stack(
            self.config.env_file, self.config.compose_file, self.effective, build=self.config.build
        )
        return f"api healthy={result.get('healthy')}"

    def _seed_users(self) -> str:
        if self.config.skip_smoke:
            return "skipped (--skip-smoke)"
        deployment.seed_tenant(
            self.config.env_file,
            self.config.compose_file,
            self.effective,
            self.config.peer_tenant_slug,
        )
        deployment.seed_user(
            self.config.env_file,
            self.config.compose_file,
            self.effective,
            self.config.owner_email,
            self.config.owner_password,
            self.config.tenant_slug,
            "owner",
        )
        deployment.seed_user(
            self.config.env_file,
            self.config.compose_file,
            self.effective,
            self.config.peer_email,
            self.config.peer_password,
            self.config.peer_tenant_slug,
            "owner",
        )
        return "tenant owners seeded"

    def _evaluate(self) -> str:
        work = self.config.work_dir
        work.mkdir(parents=True, exist_ok=True)
        (work / "golden-set.json").write_bytes(Path(self.config.golden_file).read_bytes())
        volume = f"{work.resolve().as_posix()}:/onboard-out"
        args = [
            "run",
            "--rm",
            "-v",
            volume,
            "api",
            "agentic-rag-evaluate",
            "--golden-file",
            "/onboard-out/golden-set.json",
            "--output",
            "/onboard-out/evaluation-report.json",
        ]
        if self.config.fail_under_recall is not None:
            args += ["--fail-under-recall", str(self.config.fail_under_recall)]
        result = deployment.run_compose(
            args,
            env_file=self.config.env_file,
            compose_file=self.config.compose_file,
            env=self.effective,
            check=False,
            capture=True,
        )
        report_path = work / "evaluation-report.json"
        if report_path.exists():
            self.evaluation = json.loads(report_path.read_text(encoding="utf-8"))
        if result.returncode != 0:
            tail = "\n".join((result.stderr or result.stdout or "").splitlines()[-5:])
            raise OnboardError(f"evaluation failed (exit {result.returncode}). {tail}".strip())
        metrics = self.evaluation.get("metrics", {})
        return f"recall@k={metrics.get('recall_at_k')}"

    def _smoke(self) -> str:
        if self.config.skip_smoke:
            return "skipped (--skip-smoke)"
        result = deployment.run_smoke(
            base_url=self.config.base_url,
            acme_email=self.config.owner_email,
            acme_password=self.config.owner_password,
            globex_email=self.config.peer_email,
            globex_password=self.config.peer_password,
            acme_slug=self.config.tenant_slug,
            globex_slug=self.config.peer_tenant_slug,
            smoke_query=self.config.smoke_query,
            smoke_source=self.config.smoke_source,
            smoke_expect=self.config.smoke_expect,
        )
        self.smoke_checks = list(result.get("checks") or [])
        return f"{len(self.smoke_checks)} smoke checks passed"

    # -- evidence ------------------------------------------------------------

    def _evidence_pack(self) -> Dict[str, Any]:
        posture_keys = [
            "AUTH_MODE",
            "DEPLOYMENT_PROFILE",
            "VECTOR_STORE",
            "RATE_LIMIT_PER_MINUTE",
            "RATE_LIMIT_STORE",
            "TENANT_DAILY_TOKEN_CAP",
            "JOB_PAYLOAD_RETENTION_DAYS",
            "OIDC_REQUIRE_EMAIL_VERIFIED",
            "RETRIEVAL_PROFILE",
        ]
        commit = "unknown"
        try:
            out = subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(deployment.REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=10,
            )
            if out.returncode == 0 and out.stdout.strip():
                commit = out.stdout.strip()
        except Exception:  # noqa: BLE001 - evidence stamp is best-effort
            commit = "unknown"
        stake_name = self._stake_preset_name()
        pack: Dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_commit": commit,
            "tenant_slug": self.config.tenant_slug,
            "peer_tenant_slug": self.config.peer_tenant_slug,
            "stake_preset": stake_name,
            "tenant_stake": {
                "stake_profile": stake_name,
                "data_classification": self.config.data_classification,
                "retention_days": self.config.retention_days,
                "applied_on": "tenant creation (pre-existing tenants keep stored stake)",
            },
            "posture": {k: self.effective.get(k) for k in posture_keys if k in self.effective},
            "recommendation": {
                "archetype": self.recommendation.get("archetype"),
                "base_profile": self.recommendation.get("base_profile"),
                "overrides": self.recommendation.get("overrides"),
                "warnings": self.recommendation.get("warnings"),
            },
            "approved": self.approved,
            "evaluation": {
                "profile_id": self.evaluation.get("profile_id"),
                "question_count": self.evaluation.get("question_count"),
                "metrics": self.evaluation.get("metrics"),
                "latency_ms": self.evaluation.get("latency_ms"),
            },
            "smoke_checks": self.smoke_checks,
            "ledger": self.ledger.data,
        }
        serialized = json.dumps(pack, indent=2, default=str)
        secrets_to_guard = [
            self.effective.get("AUTH_JWT_SECRET"),
            self.config.owner_password,
            self.config.peer_password,
            self.facts.get("owner_password"),
            self.facts.get("app_password"),
        ]
        for secret_value in secrets_to_guard:
            if secret_value and len(str(secret_value)) >= 4 and str(secret_value) in serialized:
                raise OnboardError("evidence pack would leak a secret value; refusing to write it")
        pack_path = self.config.work_dir / "evidence-pack.json"
        pack_path.parent.mkdir(parents=True, exist_ok=True)
        pack_path.write_text(serialized, encoding="utf-8")

        metrics = (self.evaluation or {}).get("metrics") or {}
        lines = [
            "# Onboarding evidence pack",
            "",
            f"- Generated: {pack['generated_at']}",
            f"- Source commit: {commit}",
            f"- Tenant: `{self.config.tenant_slug}` (peer negative-test tenant: `{self.config.peer_tenant_slug}`)",
            f"- Stake preset: {stake_name or 'none'}",
            f"- Data classification: {self.config.data_classification or 'not set (global default)'}",
            f"- Retention days: {self.config.retention_days if self.config.retention_days is not None else 'global default'}",
            f"- Approved by operator: {self.approved}",
            "",
            "## Posture (no secret values)",
            "",
            *[f"- `{k}` = {v}" for k, v in pack["posture"].items()],
            "",
            "## Recommendation",
            "",
            f"- Archetype: {pack['recommendation']['archetype']}",
            f"- Warnings: {pack['recommendation']['warnings']}",
            "",
            "## Evaluation (golden gate)",
            "",
            *[f"- {k}: {v}" for k, v in metrics.items()],
            "",
            "## Smoke checks",
            "",
            *[f"- PASS: {check}" for check in self.smoke_checks],
            "",
            "This pack contains no secret values, prompts, or document content.",
            "",
        ]
        (self.config.work_dir / "evidence-pack.md").write_text("\n".join(lines), encoding="utf-8")
        return f"evidence pack written to {pack_path}"

    # -- orchestration -------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        steps = [
            ("validate", self._validate),
            ("postgres", self._postgres),
            ("seed-tenant", self._seed_tenant),
            ("fingerprint", self._fingerprint),
            ("approve", self._approve),
            ("ingest", self._ingest),
            ("start-stack", self._start_stack),
            ("seed-users", self._seed_users),
            ("evaluate", self._evaluate),
            ("smoke", self._smoke),
        ]
        try:
            for name, fn in steps:
                print(f"== stage: {name} ==")
                self._stage(name, fn)
        finally:
            self._stage("evidence", self._evidence_pack)
        return {
            "ledger": self.ledger.data,
            "evidence": str(self.config.work_dir / "evidence-pack.json"),
        }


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
