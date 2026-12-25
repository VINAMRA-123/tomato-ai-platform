from dataclasses import dataclass

from app.core.config import Settings
from app.services.budget import BudgetManager
from app.services.ratelimit import RateLimiter


@dataclass
class Limits:
    """Per-request admission controls (kept on app.state like `resilience`)."""

    rate: RateLimiter
    budget: BudgetManager


def build_limits(settings: Settings) -> Limits:
    return Limits(
        rate=RateLimiter(settings.rpm_window_seconds),
        budget=BudgetManager(settings.budget_counter_ttl_seconds),
    )
