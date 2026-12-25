"""Prompt registry API. Everything is scoped to the calling team's API key."""

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from app.api.deps import authenticate
from app.core.errors import GatewayError
from app.services import prompts as registry
from app.services.auth import AuthContext

router = APIRouter(prefix="/v1/prompts")


class CreatePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    messages: list[dict]
    note: str | None = None


class Promote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int


class Render(BaseModel):
    model_config = ConfigDict(extra="forbid")
    variables: dict = {}
    version: int | None = None


@router.post("")
async def create(body: CreatePrompt, auth: AuthContext = Depends(authenticate)):
    created = await registry.create_version(auth.team_id, body.name, body.messages, body.note)
    return JSONResponse(
        {"name": created.name, "version": created.version, "variables": created.variables, "active": created.active},
        status_code=201,
    )


@router.get("")
async def list_all(auth: AuthContext = Depends(authenticate)):
    return {"prompts": await registry.list_prompts(auth.team_id)}


@router.get("/{name}")
async def describe(name: str, auth: AuthContext = Depends(authenticate)):
    return await registry.describe(auth.team_id, name)


@router.get("/{name}/versions/{version}")
async def get_version(name: str, version: int, auth: AuthContext = Depends(authenticate)):
    v = await registry.get_version(auth.team_id, name, version)
    return {"name": v.name, "version": v.version, "active": v.active, "messages": v.messages, "variables": v.variables, "note": v.note}


@router.post("/{name}/promote")
async def promote(name: str, body: Promote, auth: AuthContext = Depends(authenticate)):
    previous, active = await registry.promote(auth.team_id, name, body.version)
    return {"name": name, "active_version": active, "previous_version": previous}


@router.post("/{name}/render")
async def render(name: str, body: Render, auth: AuthContext = Depends(authenticate)):
    """Dry run: show exactly what a request would send, without calling any model."""
    v = await registry.get_version(auth.team_id, name, body.version)
    return {"name": name, "version": v.version, "messages": registry.render(v.messages, body.variables)}
