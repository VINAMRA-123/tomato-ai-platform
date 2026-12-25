from fastapi import APIRouter, Depends

from app.api.deps import authenticate, get_registry
from app.providers.registry import ProviderRegistry
from app.services.auth import AuthContext

router = APIRouter()


@router.get("/v1/models")
async def list_models(
    _: AuthContext = Depends(authenticate), registry: ProviderRegistry = Depends(get_registry)
):
    return {
        "object": "list",
        "data": [
            {"id": m.id, "object": "model", "owned_by": m.provider}
            for m in registry.catalog
            if not m.hidden and m.provider in registry.providers
        ],
    }
