"""Fake provider endpoints shared by the API-level tests."""

import json

import httpx

from app.core.config import get_settings
from app.providers.catalog import build_catalog
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.registry import ProviderRegistry

USER = [{"role": "user", "content": "hello there"}]


def groq_upstream() -> str:
    """Upstream model name the Groq adapter sends (from Settings, so defaults may change)."""
    return get_settings().groq_model


def gemini_upstream() -> str:
    return get_settings().gemini_model


def groq_id() -> str:
    """Catalog id of the Groq model, as the gateway reports it."""
    return f"groq/{groq_upstream()}"


def gemini_id() -> str:
    return f"gemini/{gemini_upstream()}"


# --------------------------------------------------------------- fake upstreams
def completion_body(text="ok", model="m"):
    return {
        "id": "up-1",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
    }


def stream_body(text="ok"):
    events = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"index": 0, "delta": {"content": text}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}},
    ]
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"


class Upstream:
    """Scriptable fake provider endpoint that records the requests it receives."""

    def __init__(self, text="ok", status=200, headers=None, handler=None):
        self.text, self.status, self.headers, self.handler = text, status, headers or {}, handler
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.handler:
            return self.handler(body)
        if self.status != 200:
            return httpx.Response(self.status, headers=self.headers, json={"error": {"message": f"http {self.status}"}})
        if body.get("stream"):
            return httpx.Response(200, content=stream_body(self.text))
        return httpx.Response(200, json=completion_body(self.text, body["model"]))


def install(client, groq: Upstream, gemini: Upstream):
    settings = get_settings()
    groq_client = httpx.AsyncClient(transport=httpx.MockTransport(groq))
    gemini_client = httpx.AsyncClient(transport=httpx.MockTransport(gemini))
    registry = ProviderRegistry(
        providers={
            "groq": GroqProvider("https://groq.test/v1", "gk", groq_client),
            "gemini": GeminiProvider("https://gem.test/v1", "mk", gemini_client),
        },
        catalog=build_catalog(settings),
    )
    client.app.state.registry = registry


# ------------------------------------------------------------ Day 3 helpers
import asyncio  # noqa: E402

from sqlalchemy import text  # noqa: E402

from app.core import redis_client  # noqa: E402
from app.core.background import drain  # noqa: E402
from app.core.database import get_database_engine  # noqa: E402

JSON_RF = {
    "type": "json_schema",
    "json_schema": {
        "name": "person",
        "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": False,
        },
    },
}


class Slow(Upstream):
    """Upstream that takes `delay` seconds and tracks how many calls overlap."""

    def __init__(self, delay=0.3, **kw):
        super().__init__(**kw)
        self.delay, self.in_flight, self.max_in_flight = delay, 0, 0

    async def __call__(self, request):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            return super().__call__(request)
        finally:
            self.in_flight -= 1


async def ledger_rows():
    await drain()
    async with get_database_engine().connect() as conn:
        rows = await conn.execute(
            text(
                "select request_id, provider, model, prompt_tokens, completion_tokens, total_tokens, "
                "cost_micro_inr, status from usage_ledger order by created_at"
            )
        )
        return [dict(r._mapping) for r in rows]


async def budget_counters(team_id=None):
    """(inr_micro, tokens) from Redis, or None when no counter exists."""
    r = redis_client.get_redis_client()
    keys = [k async for k in r.scan_iter("tomato:budget:*")]
    if not keys:
        return None
    inr = [k for k in keys if k.endswith(":inr")][0]
    tok = [k for k in keys if k.endswith(":tokens")][0]
    return int(await r.get(inr)), int(await r.get(tok))


async def set_token_budget(tokens):
    async with get_database_engine().begin() as conn:
        await conn.execute(text("update team_policies set budget_tokens = :t"), {"t": tokens})
    r = redis_client.get_redis_client()
    async for k in r.scan_iter("auth:*"):
        await r.delete(k)


# ------------------------------------------------------------ Day 4 helpers
async def settle_background(client):
    """Wait for background work (ledger, cache stores, trace emits) and the trace worker."""
    await drain()
    await client.app.state.trace_worker.flush()


async def trace_rows(client, where="true"):
    await settle_background(client)
    async with get_database_engine().connect() as conn:
        rows = await conn.execute(text(f"select * from traces where {where} order by ts"))
        return [dict(r._mapping) for r in rows]


async def set_team_policy(**columns):
    """Change team_policies columns for every team and drop the 30s auth cache."""
    sets = ", ".join(f"{k} = :{k}" for k in columns)
    async with get_database_engine().begin() as conn:
        await conn.execute(text(f"update team_policies set {sets}"), columns)
    r = redis_client.get_redis_client()
    async for k in r.scan_iter("auth:*"):
        await r.delete(k)
