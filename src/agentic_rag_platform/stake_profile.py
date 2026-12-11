"""StakeProfile Phase 1 (Milestone 6 #1): stake deployment presets.

A StakeProfile is a *deployment-posture* contract, distinct from the
per-corpus RetrievalProfile (which governs retrieval dials and is
locked by offline evaluation). It carries no secrets: files are safe to
share with client stakeholders. Phase 1 scope is deliberately a mapping
over existing settings only — no new runtime behaviour:

- Firms choose a built-in preset (`private-pilot`,
  `regulated-enterprise`) and/or override individual dials in a custom
  YAML file (`config/stake-profile.example.yaml`).
- `stake_file_to_env` generates environment values that sit *below*
  explicit env-file values in the deployment core.
- `apply_stake_profile` resolves the same values directly into
  `PlatformSettings` for library/embedder use; platform hard
  constraints (settings validation) always win last.

Precedence: platform hard constraints > stake profile > retrieval
profile selection > generated defaults.

Two resolution paths exist, and they differ by exactly one thing — the
deployment core's forced topology. `apply_stake_profile` honours stake
values as written (subject to PlatformSettings validation), while the
deployment core (`deployment.build_effective_env`, used by the start
scripts, onboard CLI, and CI) always forces, regardless of stake or
env-file values:

- ``DEPLOYMENT_PROFILE=accelerator``
- ``VECTOR_STORE=pgvector``
- ``RATE_LIMIT_PER_MINUTE=120`` when unset/0, and
  ``RATE_LIMIT_STORE=postgres`` when unset/memory

So a stake file selecting e.g. ``vector_store: pinecone`` takes effect
via the settings resolver but is overridden on the deployment path —
deliberately: those paths exist to bring up the accelerator topology.
Platform validation (auth on, rate limit > 0 with a shared store,
explicit non-default model key under the accelerator profile) applies
on both paths.

Not in Phase 1 (tracked as Phase 1.1 in
docs/architecture/milestone-6-plan.md): persisting stake on the tenant
row and per-tenant retention derived from it.
"""

from pathlib import Path
from typing import Any, Dict, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import PlatformSettings


class StakeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: Optional[str] = Field(default=None, description="Built-in preset name, if any")
    auth_mode: Optional[Literal["disabled", "local", "oidc", "api_key", "hybrid"]] = None
    deployment_profile: Optional[Literal["demo", "accelerator"]] = None
    vector_store: Optional[Literal["pinecone", "pgvector"]] = None
    rate_limit_per_minute: Optional[int] = Field(default=None, ge=0)
    rate_limit_store: Optional[Literal["memory", "sqlite", "postgres"]] = None
    tenant_daily_token_cap: Optional[int] = Field(default=None, ge=0)
    # Per-job budgets (Milestone 8 #3): 0/unset = unlimited.
    job_deadline_seconds: Optional[int] = Field(default=None, ge=0)
    job_token_budget: Optional[int] = Field(default=None, ge=0)
    job_max_llm_calls: Optional[int] = Field(default=None, ge=0)
    job_payload_retention_days: Optional[int] = Field(default=None, ge=0)
    oidc_require_email_verified: Optional[bool] = None
    # Selection only: which registered retrieval profile to run. Dials
    # themselves stay owned by the versioned RetrievalProfile +
    # evaluation lock-in, never by a stakeholder file.
    retrieval_profile: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _regulated_floor(self) -> "StakeProfile":
        effective = self.effective()
        if (
            self.preset == "regulated-enterprise"
            and effective.get("oidc_require_email_verified") is not True
        ):
            raise ValueError(
                "regulated-enterprise forces oidc_require_email_verified=true; "
                "it cannot be relaxed by a stake file override."
            )
        return self

    def effective(self) -> Dict[str, Any]:
        """Preset values merged under explicitly-set fields."""
        merged: Dict[str, Any] = {}
        if self.preset:
            merged.update(preset_values(self.preset))
        merged.update(self.model_dump(exclude_unset=True))
        merged.pop("preset", None)
        return merged


# Preset starting points, not compliance claims: regulated-enterprise is
# a posture (federated auth with verified-email linking, long retention,
# a finite daily token budget), tuned per engagement.
_PRESETS: Dict[str, Dict[str, Any]] = {
    "private-pilot": {
        "auth_mode": "local",
        "deployment_profile": "accelerator",
        "vector_store": "pgvector",
        "rate_limit_per_minute": 120,
        "rate_limit_store": "postgres",
        "tenant_daily_token_cap": 0,  # nosec B105
        "job_deadline_seconds": 0,
        "job_token_budget": 0,
        "job_max_llm_calls": 0,
        "job_payload_retention_days": 7,
        "oidc_require_email_verified": False,
    },
    "regulated-enterprise": {
        "auth_mode": "oidc",
        "deployment_profile": "accelerator",
        "vector_store": "pgvector",
        "rate_limit_per_minute": 120,
        "rate_limit_store": "postgres",
        "tenant_daily_token_cap": 1000000,  # nosec B105
        "job_deadline_seconds": 900,
        "job_token_budget": 200000,
        "job_max_llm_calls": 100,
        "job_payload_retention_days": 30,
        "oidc_require_email_verified": True,
    },
}

# Public preset names (dispatcher routing validates against this set).
PRESET_NAMES = frozenset(_PRESETS)

_ENV_NAMES = {
    "auth_mode": "AUTH_MODE",
    "deployment_profile": "DEPLOYMENT_PROFILE",
    "vector_store": "VECTOR_STORE",
    "rate_limit_per_minute": "RATE_LIMIT_PER_MINUTE",
    "rate_limit_store": "RATE_LIMIT_STORE",
    "tenant_daily_token_cap": "TENANT_DAILY_TOKEN_CAP",  # nosec B105
    "job_deadline_seconds": "JOB_DEADLINE_SECONDS",
    "job_token_budget": "JOB_TOKEN_BUDGET",
    "job_max_llm_calls": "JOB_MAX_LLM_CALLS",
    "job_payload_retention_days": "JOB_PAYLOAD_RETENTION_DAYS",
    "oidc_require_email_verified": "OIDC_REQUIRE_EMAIL_VERIFIED",
    "retrieval_profile": "RETRIEVAL_PROFILE",
}


def preset_values(name: str) -> Dict[str, Any]:
    if name not in _PRESETS:
        raise ValueError(
            f"Unknown stake preset {name!r}. Valid presets: {', '.join(sorted(_PRESETS))}."
        )
    return dict(_PRESETS[name])


def load_stake_profile(path: Path) -> StakeProfile:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Stake profile file must be a YAML mapping.")
    return StakeProfile.model_validate(data)


def stake_to_env(stake: StakeProfile) -> Dict[str, str]:
    env: Dict[str, str] = {}
    for field_name, value in stake.effective().items():
        env_name = _ENV_NAMES[field_name]
        if isinstance(value, bool):
            env[env_name] = "true" if value else "false"
        else:
            env[env_name] = str(value)
    return env


def stake_file_to_env(path: Path) -> Dict[str, str]:
    return stake_to_env(load_stake_profile(path))


def apply_stake_profile(settings: PlatformSettings, stake: StakeProfile) -> PlatformSettings:
    """Resolve a stake profile into settings; hard validation runs last."""
    from dataclasses import replace

    effective = stake.effective()
    overrides: Dict[str, Any] = {}
    field_map = {
        "auth_mode": "auth_mode",
        "deployment_profile": "deployment_profile",
        "vector_store": "vector_store_backend",
        "rate_limit_per_minute": "rate_limit_requests_per_minute",
        "rate_limit_store": "rate_limit_store",
        "tenant_daily_token_cap": "tenant_daily_token_cap",  # nosec B105
        "job_deadline_seconds": "job_deadline_seconds",
        "job_token_budget": "job_token_budget",
        "job_max_llm_calls": "job_max_llm_calls",
        "job_payload_retention_days": "job_payload_retention_days",
        "oidc_require_email_verified": "oidc_require_email_verified",
        "retrieval_profile": "retrieval_profile",
    }
    for stake_field, settings_field in field_map.items():
        if stake_field in effective:
            overrides[settings_field] = effective[stake_field]
    return replace(settings, **overrides)
