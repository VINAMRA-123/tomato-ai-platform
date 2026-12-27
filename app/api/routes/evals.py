"""Eval API: start a run, poll it, list runs, and set up the demo prompts."""

import json

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import text

from app.api.deps import authenticate, get_registry
from app.core.database import get_database_engine
from app.core.errors import GatewayError
from app.evals import runner
from app.evals.dataset import DATASETS, LABELS, Item
from app.providers.catalog import resolve_model
from app.providers.registry import ProviderRegistry
from app.services import prompts as prompt_registry
from app.services.auth import AuthContext

router = APIRouter(prefix="/v1/evals")
MAX_ITEMS, MAX_VERSIONS, MAX_MODELS = 100, 4, 4

DEMO_V1 = [
    {"role": "system", "content": "You are a support assistant. Read the customer's message and classify it into one of these categories: refund, shipping, billing, account, other."},
    {"role": "user", "content": "{{ticket}}"},
]
DEMO_V2 = [
    {"role": "system", "content": "You are a ticket classifier. Reply with ONLY one lowercase word from this list: refund, shipping, billing, account, other. No punctuation, no explanation."},
    {"role": "user", "content": "{{ticket}}"},
]


class InlineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: str
    expected: str


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str
    versions: list[int]
    models: list[str]
    dataset: str = "ticket-triage"
    items: list[InlineItem] | None = None  # overrides `dataset`
    limit: int | None = None
    input_variable: str = "ticket"
    max_tokens: int = 100


def _bad(code: str, message: str, status: int = 400) -> GatewayError:
    return GatewayError(status, code, message)


@router.post("/demo-setup")
async def demo_setup(auth: AuthContext = Depends(authenticate)):
    """Create the 'ticket-triage' prompt (v1 chatty, v2 strict) for this team if it is missing."""
    try:
        existing = await prompt_registry.describe(auth.team_id, "ticket-triage")
        return {"name": "ticket-triage", "created": False, "versions": [v["version"] for v in existing["versions"]]}
    except GatewayError:
        pass
    await prompt_registry.create_version(auth.team_id, "ticket-triage", DEMO_V1, "v1: loosely worded")
    await prompt_registry.create_version(auth.team_id, "ticket-triage", DEMO_V2, "v2: strict single-word output")
    return JSONResponse({"name": "ticket-triage", "created": True, "versions": [1, 2], "active_version": 1}, status_code=201)



@router.post("/run")
async def start_run(
    body: RunRequest,
    request: Request,
    auth: AuthContext = Depends(authenticate),
    registry: ProviderRegistry = Depends(get_registry),
    authorization: str = Header(),
):
    if not (1 <= len(body.versions) <= MAX_VERSIONS) or len(set(body.versions)) != len(body.versions):
        raise _bad("invalid_eval", f"Give 1-{MAX_VERSIONS} distinct prompt versions.")

    if not (1 <= len(body.models) <= MAX_MODELS) or len(set(body.models)) != len(body.models):
        raise _bad("invalid_eval", f"Give 1-{MAX_MODELS} distinct models.")

    # Validate dataset before model names.
    if body.items is not None:
        items = [
            Item(f"item-{i + 1}", it.input, it.expected.strip().lower())
            for i, it in enumerate(body.items)
        ]
        labels = sorted({it.expected for it in items})
    elif body.dataset in DATASETS:
        items = DATASETS[body.dataset]()
        labels = list(LABELS)
    else:
        raise _bad(
            "unknown_dataset",
            f"Unknown dataset '{body.dataset}'. Available: {sorted(DATASETS)}."
        )

    if body.limit is not None:
        if body.limit < 1:
            raise _bad("invalid_eval", "limit must be at least 1.")
        items = items[:body.limit]

    if not items or len(items) > MAX_ITEMS:
        raise _bad("invalid_eval", f"An eval needs 1-{MAX_ITEMS} items.")

    if not (1 <= body.max_tokens <= 500):
        raise _bad("invalid_eval", "max_tokens must be 1-500.")

    # Validate prompt and versions.
    template_vars = set()
    for v in body.versions:
        pv = await prompt_registry.get_version(auth.team_id, body.prompt, v)
        template_vars |= set(pv.variables)

    if template_vars - {body.input_variable}:
        raise _bad(
            "invalid_eval",
            f"Prompt variables {sorted(template_vars - {body.input_variable})} "
            f"are not supplied; evals fill only '{body.input_variable}'."
        )

    # Validate model names exactly once.
    providers = {}
    for name in body.models:
        model = resolve_model(registry.catalog, name)
        if model is None or model.provider not in registry.providers:
            raise _bad(
                "unknown_model",
                f"'{name}' is not a model this gateway can serve; evals need explicit models."
            )
        providers[name] = model.provider

    total = len(items) * len(body.versions) * len(body.models)

    cfg = {
        "prompt": body.prompt,
        "versions": body.versions,
        "models": body.models,
        "providers": providers,
        "input_variable": body.input_variable,
        "labels": labels,
        "max_tokens": body.max_tokens,
        "dataset": "inline" if body.items is not None else body.dataset,
        "items": len(items),
    }

    async with get_database_engine().begin() as conn:
        # One run per team at a time: a run is dozens of billed calls.
        running = (
            await conn.execute(
                text(
                    "select 1 from eval_runs "
                    "where team_id = cast(:t as uuid) and status = 'running'"
                ),
                {"t": auth.team_id},
            )
        ).first()

        if running:
            raise GatewayError(
                409,
                "eval_already_running",
                "This team already has an eval running. Wait for it to finish."
            )

        run_id = (
            await conn.execute(
                text(
                    "insert into eval_runs "
                    "(team_id, prompt_name, status, config, progress) values "
                    "(cast(:t as uuid), :p, 'running', cast(:c as jsonb), "
                    "cast(:g as jsonb)) returning id::text"
                ),
                {
                    "t": auth.team_id,
                    "p": body.prompt,
                    "c": json.dumps(cfg),
                    "g": json.dumps({"done": 0, "total": total}),
                },
            )
        ).scalar_one()

    runner.start(run_id, request.app, authorization, cfg, items)

    return JSONResponse(
        {"id": run_id, "status": "running", "total_calls": total},
        status_code=202,
    )


def _row(r, full: bool) -> dict:
    out = {
        "id": r.id, "prompt": r.prompt_name, "status": r.status, "progress": r.progress,
        "created_at": r.created_at.isoformat(), "finished_at": r.finished_at.isoformat() if r.finished_at else None,
    }
    if full:
        out.update(config=r.config, results=r.results, error=r.error)
    return out


_COLS = "id::text as id, prompt_name, status, progress, config, results, error, created_at, finished_at"


@router.get("")
async def list_runs(auth: AuthContext = Depends(authenticate)):
    async with get_database_engine().connect() as conn:
        rows = await conn.execute(
            text(f"select {_COLS} from eval_runs where team_id = cast(:t as uuid) order by created_at desc limit 20"), {"t": auth.team_id}
        )
        return {"runs": [_row(r, False) for r in rows]}


@router.get("/{run_id}")
async def get_run(run_id: str, auth: AuthContext = Depends(authenticate)):
    try:
        async with get_database_engine().connect() as conn:
            r = (
                await conn.execute(
                    text(f"select {_COLS} from eval_runs where id = cast(:i as uuid) and team_id = cast(:t as uuid)"),
                    {"i": run_id, "t": auth.team_id},
                )
            ).first()
    except Exception:  # not a valid uuid
        r = None
    if r is None:
        raise GatewayError(404, "eval_not_found", "Eval run not found.")
    return _row(r, True)
