"""Redacted evidence pack for onboarding (Milestone 11 #3b split).

Extracted from `OnboardRun._evidence_pack` in the former monolithic
`onboarding.py` (body moved verbatim apart from the receiver rename
self -> run); `OnboardRun._evidence_pack` delegates here. The pack
is redacted by construction (posture keys only, never secret
values) and verified before writing.
"""

import json
import subprocess  # nosec B404 - git stamp only
from datetime import datetime, timezone
from typing import Any, Dict

from . import deployment
from .onboarding_stages import OnboardError


def build_evidence_pack(run) -> Dict[str, Any]:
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
    stake_name = run._stake_preset_name()
    pack: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "tenant_slug": run.config.tenant_slug,
        "peer_tenant_slug": run.config.peer_tenant_slug,
        "stake_preset": stake_name,
        "tenant_stake": {
            "stake_profile": stake_name,
            "data_classification": run.config.data_classification,
            "retention_days": run.config.retention_days,
            "applied_on": "tenant creation (pre-existing tenants keep stored stake)",
        },
        "posture": {k: run.effective.get(k) for k in posture_keys if k in run.effective},
        "recommendation": {
            "archetype": run.recommendation.get("archetype"),
            "base_profile": run.recommendation.get("base_profile"),
            "overrides": run.recommendation.get("overrides"),
            "warnings": run.recommendation.get("warnings"),
        },
        "approved": run.approved,
        "evaluation": {
            "profile_id": run.evaluation.get("profile_id"),
            "question_count": run.evaluation.get("question_count"),
            "metrics": run.evaluation.get("metrics"),
            "latency_ms": run.evaluation.get("latency_ms"),
        },
        "smoke_checks": run.smoke_checks,
        "ledger": run.ledger.data,
    }
    serialized = json.dumps(pack, indent=2, default=str)
    secrets_to_guard = [
        run.effective.get("AUTH_JWT_SECRET"),
        run.config.owner_password,
        run.config.peer_password,
        run.facts.get("owner_password"),
        run.facts.get("app_password"),
    ]
    for secret_value in secrets_to_guard:
        if secret_value and len(str(secret_value)) >= 4 and str(secret_value) in serialized:
            raise OnboardError("evidence pack would leak a secret value; refusing to write it")
    pack_path = run.config.work_dir / "evidence-pack.json"
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    pack_path.write_text(serialized, encoding="utf-8")

    metrics = (run.evaluation or {}).get("metrics") or {}
    lines = [
        "# Onboarding evidence pack",
        "",
        f"- Generated: {pack['generated_at']}",
        f"- Source commit: {commit}",
        f"- Tenant: `{run.config.tenant_slug}` (peer negative-test tenant: `{run.config.peer_tenant_slug}`)",
        f"- Stake preset: {stake_name or 'none'}",
        f"- Data classification: {run.config.data_classification or 'not set (global default)'}",
        f"- Retention days: {run.config.retention_days if run.config.retention_days is not None else 'global default'}",
        f"- Approved by operator: {run.approved}",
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
        *[f"- PASS: {check}" for check in run.smoke_checks],
        "",
        "This pack contains no secret values, prompts, or document content.",
        "",
    ]
    (run.config.work_dir / "evidence-pack.md").write_text("\n".join(lines), encoding="utf-8")
    return f"evidence pack written to {pack_path}"
