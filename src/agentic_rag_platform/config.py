"""Central typed settings.

One validated settings object replaces environment-variable reads
scattered across the API, retrieval graph, ingestion, and storage
layers. Components accept a ``PlatformSettings`` (or build one via
:meth:`PlatformSettings.from_env`); tests can construct settings
directly with explicit values.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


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
        if not 1 <= self.api_port <= 65535:
            raise ConfigurationError("api_port must be between 1 and 65535.")
        if not self.retrieval_profile.strip():
            raise ConfigurationError("retrieval_profile must not be blank.")
        backend = (self.vector_store_backend or "").strip().lower()
        if backend not in {"pinecone", "pgvector"}:
            raise ConfigurationError("vector_store_backend must be 'pinecone' or 'pgvector'.")
        object.__setattr__(self, "vector_store_backend", backend)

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
