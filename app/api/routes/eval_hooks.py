"""Test hooks used by the organisers' automated tests.

Contract (kept exactly):
  POST /api/eval/team       optional {"rpm", "budget_inr", "blocked_topics"} -> {"api_key"}
  GET  /api/eval/providers  -> {"providers": [...]} the names X-Tomato-Chaos accepts
Both return 404 unless TOMATO_EVAL_HOOKS=1.
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import get_registry, require_eval_hooks
from app.core.config import Settings, get_settings
from app.providers.registry import ProviderRegistry
from app.services.teams import create_team_with_key

router = APIRouter(prefix="/api/eval", dependencies=[Depends(require_eval_hooks)])


class EvalTeamRequest(BaseModel):
    rpm: int | None = Field(default=None, ge=1)
    budget_inr: float | None = Field(default=None, ge=0)
    blocked_topics: list[str] | None = None


def _cap(requested, default, ceiling):
    """Omitted -> default; explicit -> clamped to the ceiling (None = unlimited)."""
    value = default if requested is None else requested
    if value is not None and ceiling is not None:
        value = min(value, ceiling)
    return value


@router.post("/team")
async def create_eval_team(
    body: EvalTeamRequest | None = None, settings: Settings = Depends(get_settings)
):
    body = body or EvalTeamRequest()
    rpm = _cap(body.rpm, settings.eval_team_default_rpm, settings.eval_team_max_rpm)
    budget = _cap(body.budget_inr, settings.eval_team_default_budget_inr, settings.eval_team_max_budget_inr)
    _, api_key = await create_team_with_key(rpm=rpm, budget_inr=budget, blocked_topics=body.blocked_topics)
    return {"api_key": api_key}


@router.get("/providers")
async def list_providers(registry: ProviderRegistry = Depends(get_registry)):
    return {"providers": registry.public_provider_names()}
