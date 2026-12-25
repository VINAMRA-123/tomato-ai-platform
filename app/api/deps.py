from fastapi import Depends, Header, Request

from app.core.config import Settings, get_settings
from app.core.errors import GatewayError
from app.providers.registry import ProviderRegistry
from app.services.auth import AuthContext, lookup_api_key
from app.services.cache import SemanticCache
from app.services.limits import Limits
from app.services.resilience import Resilience
from app.services.traces import TraceRecorder


def get_registry(request: Request) -> ProviderRegistry:
    return request.app.state.registry


def get_resilience(request: Request) -> Resilience:
    return request.app.state.resilience


def get_limits(request: Request) -> Limits:
    return request.app.state.limits


def get_cache(request: Request) -> SemanticCache:
    return request.app.state.cache


def get_tracer(request: Request) -> TraceRecorder:
    return request.app.state.tracer


async def authenticate(authorization: str | None = Header(default=None)) -> AuthContext:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise GatewayError(
            401,
            "invalid_api_key",
            "Missing API key. Send 'Authorization: Bearer <key>'.",
            "authentication_error",
        )
    raw_key = authorization[7:].strip()
    try:
        ctx = await lookup_api_key(raw_key)
    except Exception as exc:
        raise GatewayError(
            503, "auth_unavailable", "Authentication backend unavailable.", "api_error"
        ) from exc
    if ctx is None:
        raise GatewayError(401, "invalid_api_key", "Invalid API key.", "authentication_error")
    return ctx


def require_eval_hooks(settings: Settings = Depends(get_settings)) -> None:
    """Eval hooks exist only on deployments that opt in with TOMATO_EVAL_HOOKS=1."""
    if not settings.tomato_eval_hooks:
        raise GatewayError(404, "not_found", "Not found.", "invalid_request_error")
