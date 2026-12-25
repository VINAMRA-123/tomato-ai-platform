from dataclasses import dataclass

from app.core.config import Settings
from app.services.breaker import BreakerConfig, CircuitBreaker
from app.services.latency import LatencyTracker


@dataclass(frozen=True)
class ResilienceConfig:
    max_attempts: int = 3
    retry_backoff_base_ms: int = 150
    first_byte_timeout_s: float = 12.0
    total_timeout_s: float = 45.0


@dataclass
class Resilience:
    """Everything the executor needs besides the providers themselves."""

    config: ResilienceConfig
    breaker: CircuitBreaker
    latency: LatencyTracker


def build_resilience(settings: Settings) -> Resilience:
    return Resilience(
        config=ResilienceConfig(
            max_attempts=settings.max_attempts,
            retry_backoff_base_ms=settings.retry_backoff_base_ms,
            first_byte_timeout_s=settings.first_byte_timeout_seconds,
            total_timeout_s=settings.request_timeout_seconds,
        ),
        breaker=CircuitBreaker(
            BreakerConfig(
                failure_threshold=settings.breaker_failure_threshold,
                window_s=settings.breaker_window_seconds,
                cooldown_s=settings.breaker_cooldown_seconds,
                max_cooldown_s=settings.breaker_max_cooldown_seconds,
                probe_ttl_s=settings.breaker_probe_ttl_seconds,
            )
        ),
        latency=LatencyTracker(),
    )
