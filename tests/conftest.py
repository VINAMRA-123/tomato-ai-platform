"""Shared fixtures.

Database/Redis tests NEVER touch your real data: they require TEST_DATABASE_URL
(a separate Neon branch or local Postgres) and use Redis database 15 by default
(TEST_REDIS_URL). Without TEST_DATABASE_URL those tests are skipped, not failed.
Tables in the test database are truncated before every test.
"""

import json
import os
from contextlib import asynccontextmanager

import httpx
import pytest
import pytest_asyncio
from dotenv import load_dotenv

load_dotenv()
from sqlalchemy import text

from app.core.config import get_settings
from app.core import database, redis_client

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
TEST_REDIS_URL = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")


async def _reset_singletons() -> None:
    await database.close_database()
    await redis_client.close_redis()
    get_settings.cache_clear()


@asynccontextmanager
async def running_app(monkeypatch, **overrides):
    """Boot the real app (lifespan included) against the test database/Redis."""
    if not TEST_DATABASE_URL:
        pytest.skip("set TEST_DATABASE_URL to run database-backed tests")

    env = {
        "DATABASE_URL": TEST_DATABASE_URL,
        "REDIS_URL": TEST_REDIS_URL,
        "GROQ_API_KEY": "test-groq-key",
        "GEMINI_API_KEY": "test-gemini-key",
        "TOMATO_EVAL_HOOKS": "1",
        "ENABLE_MOCK_PROVIDER": "1",
        "RETRY_BACKOFF_BASE_MS": "1",  # keep retry tests fast
        "EMBEDDER": "hash",  # tests never download a model
        "TRACE_BLOCK_MS": "50",  # keep worker flushes quick in tests
        "CACHE_ENABLED": "0",  # repeated identical prompts must reach the provider; cache tests opt in
    }
    env.update(overrides)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    await _reset_singletons()
    from app.main import app

    async with app.router.lifespan_context(app):
        async with database.get_database_engine().begin() as conn:
            await conn.execute(text("truncate teams cascade"))
        await redis_client.get_redis_client().flushdb()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            client.app = app  # convenience for tests that swap app.state.registry
            yield client
    await _reset_singletons()


@pytest_asyncio.fixture
async def client(monkeypatch):
    async with running_app(monkeypatch) as c:
        yield c


@pytest_asyncio.fixture
async def api_key(client):
    resp = await client.post("/api/eval/team", json={})
    return resp.json()["api_key"]


@pytest.fixture
def auth(api_key):
    return {"Authorization": f"Bearer {api_key}"}


def parse_sse(body: str) -> list[dict | str]:
    """Return the decoded `data:` payloads of an SSE body ('[DONE]' stays a string)."""
    events: list[dict | str] = []
    for block in body.split("\n\n"):
        block = block.strip()
        if block.startswith("data:"):
            data = block[5:].strip()
            events.append(data if data == "[DONE]" else json.loads(data))
    return events
