from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Tomato AI Platform"
    app_env: str = "development"
    debug: bool = True

    # Database
    database_url: str

    # Redis / Memurai
    redis_url: str = "redis://localhost:6379/0"

    # LLM providers
    groq_api_key: SecretStr
    gemini_api_key: SecretStr

    # Provider defaults
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"

    groq_model: str = "openai/gpt-oss-120b"
    gemini_model: str = "gemini-3.5-flash-lite"

    # Gateway
    default_max_tokens: int = 1024
    request_timeout_seconds: float = 45.0
    provider_connect_timeout_seconds: float = 3.0

    # Resilience (see ARCHITECTURE.md section 4)
    max_attempts: int = 3
    retry_backoff_base_ms: int = 150
    first_byte_timeout_seconds: float = 12.0
    breaker_failure_threshold: int = 5
    breaker_window_seconds: float = 30.0
    breaker_cooldown_seconds: float = 20.0
    breaker_max_cooldown_seconds: float = 120.0
    breaker_probe_ttl_seconds: float = 60.0  # longer than the 45s provider request timeout

    # Auth
    auth_cache_ttl_seconds: int = 30

    # Limits and guardrails (see ARCHITECTURE.md sections 5 and 6)
    rpm_window_seconds: float = 60.0
    budget_counter_ttl_seconds: int = 21600
    redact_output: bool = True

    # Semantic cache (see ARCHITECTURE.md section 7)
    cache_enabled: bool = True
    embedder: str = "fastembed"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    cache_max_entries_per_team: int = 500
    cache_warm_limit: int = 5000

    # Traces and dashboard
    traces_enabled: bool = True
    trace_stream_maxlen: int = 100_000
    trace_batch_size: int = 200
    trace_block_ms: int = 1000
    dashboard_token: SecretStr | None = None

    # Pricing
    usd_inr: float = 88.0

    # Feature flags
    tomato_eval_hooks: bool = False
    eval_team_default_rpm: int | None = None
    eval_team_default_budget_inr: float | None = None
    eval_team_max_rpm: int | None = None
    eval_team_max_budget_inr: float | None = None
    enable_mock_provider: bool = False
    mock_latency_ms: float = 0.0  # simulated provider latency (load tests only)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
