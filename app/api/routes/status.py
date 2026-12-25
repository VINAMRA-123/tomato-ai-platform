from fastapi import APIRouter, Depends

from app.api.deps import get_registry, get_resilience
from app.providers.registry import ProviderRegistry
from app.services.resilience import Resilience

router = APIRouter()


@router.get("/health/breakers")
async def breaker_status(
    registry: ProviderRegistry = Depends(get_registry),
    res: Resilience = Depends(get_resilience),
):
    """Circuit-breaker state per provider, plus measured latency. No secrets."""
    return {
        "providers": {
            name: await res.breaker.snapshot(name) for name in registry.public_provider_names()
        },
        "latency_ewma_ms": await res.latency.get_all(),
    }
