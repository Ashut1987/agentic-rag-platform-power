"""Central typed settings.

One validated settings object replaces environment-variable reads
scattered across the API, retrieval graph, ingestion, and storage
layers. Components accept a ``PlatformSettings`` (or build one via
:meth:`PlatformSettings.from_env`); tests can construct settings
directly with explicit values.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


class ConfigurationError(RuntimeError):
    """Raised when required configuration is missing or inconsistent."""


def _env_bool(name: str, default: bool = False) -> bool:
    return (
        os.getenv(name, "").strip().lower() in {"1", "true", "yes"}
        if name in os.environ
        else default
    )


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


@dataclass(frozen=True)
class PlatformSettings:
    # API transport
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: List[str] = field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )
    request_timeout_seconds: float = 300.0
    # Telemetry / monitoring
    telemetry_db_file: Path = Path(".state/request_metrics.sqlite3")
    telemetry_prune_interval_seconds: float = 86400.0
    monitoring_api_key: str = ""
    # Authentication (Milestone 4). Clients choose a mode at deploy time:
    # disabled (local dev only) | local (Argon2 users in the app DB) |
    # oidc (federated IdP) | api_key (service clients only) |
    # hybrid (local + oidc). Default disabled preserves pre-auth behaviour.
    auth_mode: str = "disabled"
    deployment_profile: str = "demo"
    app_db_file: Path = Path(".state/app.sqlite3")
    auth_jwt_secret: Optional[str] = None
    auth_access_token_minutes: int = 30
    auth_refresh_token_days: int = 7
    job_payload_retention_days: int = 7
    rate_limit_requests_per_minute: int = 0
    rate_limit_store: str = "memory"
    # Milestone 11 #9: honour X-Forwarded-For for the login per-IP
    # throttle only behind a documented proxy deployment (the proxy
    # must overwrite, not append, the header). Default off: the
    # socket peer is the client identity.
    auth_trust_proxy_headers: bool = False
    # Soft per-tenant daily token cap (Milestone 6 #5b): 0 disables.
    # Measured in reported tokens (in+out) per UTC day; unmeasured rows
    # (endpoint reported no usage) are surfaced separately and never
    # block on their own. Enforced at submit and at worker execution.
    tenant_daily_token_cap: int = 0
    # Per-job budgets (Milestone 8 #3): 0 = unlimited. Stake presets
    # may override these per tenant (see stake_profile presets).
    job_deadline_seconds: int = 0
    job_token_budget: int = 0
    job_max_llm_calls: int = 0
    # Health alert hooks (Milestone 8 #6): webhook URL empty = log-only.
    alert_webhook_url: str = ""
    alert_lease_spike_threshold: int = 5
    alert_stall_after_seconds: int = 60
    oidc_issuer_url: Optional[str] = None
    oidc_audience: Optional[str] = None
    oidc_jwks_uri: Optional[str] = None
    # When true, an OIDC `email` claim is trusted for account linking/JIT
    # provisioning only if the IdP also asserts email_verified. The
    # regulated-enterprise stake preset forces this on; the accelerator
    # profile requires it for oidc/hybrid (R3, validation below); other
    # deployments may relax it as a documented risk (Milestone 6 #7).
    oidc_require_email_verified: bool = False
    # R3 documented-risk override: explicitly acknowledge starting an
    # accelerator oidc/hybrid deployment without email_verified
    # enforcement. Validation fails closed without it and logs a loud
    # startup warning when it is used; never set casually.
    accelerator_allow_unverified_oidc_email: bool = False
    # Vector store (Pinecone adapter defaults; adapters own their config)
    pinecone_api_key: Optional[str] = None
    pinecone_region: str = "us-east-1"
    index_name: str = "agentic-rag-poc"
    pinecone_namespace: str = "portfolio-documents"
    # Vector store backend: "pinecone" (default) or "pgvector" (hybrid).
    vector_store_backend: str = "pinecone"
    postgres_dsn: Optional[str] = None
    active_namespace_file: Path = Path(".state/active_namespace.json")
    # Embeddings. Empty means the selected retrieval profile decides;
    # from_env uses "" when EMBEDDING_MODEL is unset (see retrieval_profiles).
    embedding_model: str = "intfloat/multilingual-e5-small"
    # Retrieval profile (Milestone 3 PR-A). bootstrap-general is the
    # optimized shipped default; clients override via RETRIEVAL_PROFILE.
    retrieval_profile: str = "bootstrap-general"
    retrieval_profiles_file: Path = Path("config/retrieval-profiles.yaml")
    # LLM (OpenAI-compatible endpoint)
    local_model_base_url: str = "http://127.0.0.1:11435/v1"
    local_model_api_key: str = "local-token-bypass"
    generator_model: str = "local-model"
    critic_model: str = "local-model"
    llm_timeout_seconds: float = 60.0
    critic_timeout_seconds: float = 15.0
    max_query_rewrites: int = 1
    # Ingestion
    data_dir: Path = Path("./data_source")
    ingest_validation_timeout_seconds: float = 60.0
    index_ready_timeout_seconds: float = 60.0
    ingest_deduplicate_identical_content: bool = False

    def __post_init__(self) -> None:
        for name in (
            "request_timeout_seconds",
            "telemetry_prune_interval_seconds",
            "llm_timeout_seconds",
            "critic_timeout_seconds",
            "ingest_validation_timeout_seconds",
            "index_ready_timeout_seconds",
        ):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"{name} must not be negative.")
        if self.max_query_rewrites < 0:
            raise ConfigurationError("max_query_rewrites must not be negative.")
        if self.tenant_daily_token_cap < 0:
            raise ConfigurationError("tenant_daily_token_cap must not be negative.")
        for budget_field in ("job_deadline_seconds", "job_token_budget", "job_max_llm_calls"):
            if getattr(self, budget_field) < 0:
                raise ConfigurationError(f"{budget_field} must not be negative.")
        if self.alert_lease_spike_threshold < 0 or self.alert_stall_after_seconds < 0:
            raise ConfigurationError("alert thresholds must not be negative.")
        if not 1 <= self.api_port <= 65535:
            raise ConfigurationError("api_port must be between 1 and 65535.")
        if not self.retrieval_profile.strip():
            raise ConfigurationError("retrieval_profile must not be blank.")
        backend = (self.vector_store_backend or "").strip().lower()
        if backend not in {"pinecone", "pgvector"}:
            raise ConfigurationError("vector_store_backend must be 'pinecone' or 'pgvector'.")
        object.__setattr__(self, "vector_store_backend", backend)
        auth_mode = (self.auth_mode or "").strip().lower()
        if auth_mode not in {"disabled", "local", "oidc", "api_key", "hybrid"}:
            raise ConfigurationError(
                "auth_mode must be one of disabled, local, oidc, api_key, hybrid."
            )
        object.__setattr__(self, "auth_mode", auth_mode)
        rate_store = (self.rate_limit_store or "").strip().lower()
        if rate_store not in {"memory", "sqlite", "postgres"}:
            raise ConfigurationError("rate_limit_store must be 'memory', 'sqlite', or 'postgres'.")
        object.__setattr__(self, "rate_limit_store", rate_store)
        if rate_store == "postgres" and not self.postgres_dsn:
            raise ConfigurationError("POSTGRES_DSN is required when RATE_LIMIT_STORE=postgres.")
        deployment = (self.deployment_profile or "").strip().lower()
        if deployment not in {"demo", "accelerator"}:
            raise ConfigurationError("deployment_profile must be 'demo' or 'accelerator'.")
        object.__setattr__(self, "deployment_profile", deployment)
        if deployment == "accelerator":
            if auth_mode == "disabled":
                raise ConfigurationError(
                    "Accelerator profile requires AUTH_MODE != disabled "
                    "(local, oidc, api_key, or hybrid)."
                )
            if self.rate_limit_requests_per_minute <= 0:
                raise ConfigurationError("Accelerator profile requires RATE_LIMIT_PER_MINUTE > 0.")
            if rate_store == "memory":
                raise ConfigurationError(
                    "Accelerator profile requires RATE_LIMIT_STORE=sqlite or postgres."
                )
            if (self.local_model_api_key or "").strip() in {"", "local-token-bypass"}:
                raise ConfigurationError(
                    "Accelerator profile requires LOCAL_MODEL_API_KEY to be explicitly "
                    "set to a non-default value (the local-token-bypass default is "
                    "demo-only)."
                )
            if auth_mode in {"oidc", "hybrid"} and not self.oidc_require_email_verified:
                if not self.accelerator_allow_unverified_oidc_email:
                    raise ConfigurationError(
                        "Accelerator profile with AUTH_MODE=oidc/hybrid requires "
                        "OIDC_REQUIRE_EMAIL_VERIFIED=true (unverified-email account "
                        "linking/JIT provisioning is a documented risk); set "
                        "ACCELERATOR_ALLOW_UNVERIFIED_OIDC_EMAIL=true only as an "
                        "explicit documented-risk override."
                    )
                logger.warning(
                    "Accelerator profile starting WITHOUT oidc_require_email_verified "
                    "(ACCELERATOR_ALLOW_UNVERIFIED_OIDC_EMAIL override): unverified "
                    "email claims may link/JIT-provision accounts. Recorded risk."
                )
        if auth_mode in {"local", "hybrid"} and (
            not self.auth_jwt_secret or len(self.auth_jwt_secret) < 32
        ):
            raise ConfigurationError(
                "AUTH_JWT_SECRET (at least 32 chars) is required for local/hybrid auth modes."
            )
        if auth_mode in {"oidc", "hybrid"} and (not self.oidc_issuer_url or not self.oidc_audience):
            raise ConfigurationError(
                "OIDC_ISSUER_URL and OIDC_AUDIENCE are required for oidc/hybrid auth modes."
            )

    @classmethod
    def from_env(cls) -> "PlatformSettings":
        cors_raw = os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
        return cls(
            api_host=os.getenv("API_HOST", "127.0.0.1"),
            api_port=int(os.getenv("API_PORT", "8000")),
            cors_origins=[o.strip() for o in cors_raw.split(",") if o.strip()],
            request_timeout_seconds=_env_float("REQUEST_TIMEOUT_SECONDS", 300.0),
            telemetry_db_file=Path(
                os.getenv("TELEMETRY_DB_FILE", ".state/request_metrics.sqlite3")
            ).expanduser(),
            telemetry_prune_interval_seconds=_env_float(
                "TELEMETRY_PRUNE_INTERVAL_SECONDS", 86400.0
            ),
            monitoring_api_key=os.getenv("MONITORING_API_KEY", ""),
            auth_mode=os.getenv("AUTH_MODE", "disabled"),
            deployment_profile=os.getenv("DEPLOYMENT_PROFILE", "demo"),
            app_db_file=Path(os.getenv("APP_DB_FILE", ".state/app.sqlite3")).expanduser(),
            auth_jwt_secret=os.getenv("AUTH_JWT_SECRET") or None,
            auth_access_token_minutes=int(os.getenv("AUTH_ACCESS_TOKEN_MINUTES", "30")),
            auth_refresh_token_days=int(os.getenv("AUTH_REFRESH_TOKEN_DAYS", "7")),
            job_payload_retention_days=int(os.getenv("JOB_PAYLOAD_RETENTION_DAYS", "7")),
            rate_limit_requests_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "0")),
            rate_limit_store=os.getenv("RATE_LIMIT_STORE", "memory"),
            auth_trust_proxy_headers=_env_bool("AUTH_TRUST_PROXY_HEADERS", False),
            tenant_daily_token_cap=int(os.getenv("TENANT_DAILY_TOKEN_CAP", "0")),
            job_deadline_seconds=int(os.getenv("JOB_DEADLINE_SECONDS", "0")),
            job_token_budget=int(os.getenv("JOB_TOKEN_BUDGET", "0")),
            job_max_llm_calls=int(os.getenv("JOB_MAX_LLM_CALLS", "0")),
            alert_webhook_url=os.getenv("ALERT_WEBHOOK_URL", ""),
            alert_lease_spike_threshold=int(os.getenv("ALERT_LEASE_SPIKE_THRESHOLD", "5")),
            alert_stall_after_seconds=int(os.getenv("ALERT_STALL_AFTER_SECONDS", "60")),
            oidc_issuer_url=os.getenv("OIDC_ISSUER_URL") or None,
            oidc_audience=os.getenv("OIDC_AUDIENCE") or None,
            oidc_jwks_uri=os.getenv("OIDC_JWKS_URI") or None,
            oidc_require_email_verified=_env_bool("OIDC_REQUIRE_EMAIL_VERIFIED", False),
            accelerator_allow_unverified_oidc_email=_env_bool(
                "ACCELERATOR_ALLOW_UNVERIFIED_OIDC_EMAIL", False
            ),
            pinecone_api_key=os.getenv("PINECONE_API_KEY") or None,
            pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
            index_name=os.getenv("INDEX_NAME", "agentic-rag-poc"),
            pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "portfolio-documents"),
            vector_store_backend=os.getenv("VECTOR_STORE", "pinecone"),
            postgres_dsn=os.getenv("POSTGRES_DSN") or None,
            active_namespace_file=Path(
                os.getenv("ACTIVE_NAMESPACE_FILE", ".state/active_namespace.json")
            ).expanduser(),
            embedding_model=os.getenv("EMBEDDING_MODEL", ""),
            retrieval_profile=os.getenv("RETRIEVAL_PROFILE", "bootstrap-general").strip()
            or "bootstrap-general",
            retrieval_profiles_file=Path(
                os.getenv("RETRIEVAL_PROFILES_FILE", "config/retrieval-profiles.yaml")
            ).expanduser(),
            local_model_base_url=os.getenv(
                "LOCAL_MODEL_BASE_URL", "http://127.0.0.1:11435/v1"
            ).rstrip("/"),
            local_model_api_key=os.getenv("LOCAL_MODEL_API_KEY", "local-token-bypass"),
            generator_model=os.getenv("GENERATOR_MODEL", "local-model"),
            critic_model=os.getenv("CRITIC_MODEL", "local-model"),
            llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 60.0),
            critic_timeout_seconds=_env_float("CRITIC_TIMEOUT_SECONDS", 15.0),
            max_query_rewrites=int(os.getenv("MAX_QUERY_REWRITES", "1")),
            data_dir=Path(os.getenv("DATA_DIR", "./data_source")).expanduser(),
            ingest_validation_timeout_seconds=_env_float("INGEST_VALIDATION_TIMEOUT_SECONDS", 60.0),
            index_ready_timeout_seconds=_env_float("INDEX_READY_TIMEOUT_SECONDS", 60.0),
            ingest_deduplicate_identical_content=_env_bool(
                "INGEST_DEDUPLICATE_IDENTICAL_CONTENT", False
            ),
        )

    def worst_case_llm_seconds(self) -> float:
        """Worst-case LLM time for one retrieve_answer graph execution."""
        rewrite_cycle = (2 * self.llm_timeout_seconds) + self.critic_timeout_seconds
        return (
            self.llm_timeout_seconds
            + self.critic_timeout_seconds
            + (self.max_query_rewrites * rewrite_cycle)
        )


def load_settings() -> PlatformSettings:
    return PlatformSettings.from_env()
