from sqlalchemy import text

from app.core import redis_client
from app.core.database import get_database_engine
from app.services import auth as auth_service

CHAT = {"model": "mock/echo", "messages": [{"role": "user", "content": "hi"}]}


async def test_missing_and_malformed_authorization(client):
    for headers in ({}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer"}):
        resp = await client.post("/v1/chat/completions", json=CHAT, headers=headers)
        assert resp.status_code == 401
        assert resp.json()["error"] == {
            "message": resp.json()["error"]["message"],
            "type": "authentication_error",
            "code": "invalid_api_key",
        }


async def test_unknown_key_is_rejected(client):
    resp = await client.post("/v1/chat/completions", json=CHAT, headers={"Authorization": "Bearer tmt_nope"})
    assert resp.status_code == 401 and resp.json()["error"]["code"] == "invalid_api_key"


async def test_valid_key_is_cached_in_redis(client, auth, api_key):
    assert (await client.post("/v1/chat/completions", json=CHAT, headers=auth)).status_code == 200
    cached = await redis_client.get_redis_client().get(f"auth:{auth_service.hash_api_key(api_key)}")
    assert cached and api_key not in cached


async def test_revoked_key_stops_working_once_cache_expires(client, auth, api_key):
    await client.post("/v1/chat/completions", json=CHAT, headers=auth)
    async with get_database_engine().begin() as conn:
        await conn.execute(text("update api_keys set active = false"))
    assert (await client.post("/v1/chat/completions", json=CHAT, headers=auth)).status_code == 200
    await redis_client.get_redis_client().flushdb()
    assert (await client.post("/v1/chat/completions", json=CHAT, headers=auth)).status_code == 401


async def test_auth_still_works_when_redis_is_down(client, auth, monkeypatch):
    def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr(auth_service, "get_redis_client", broken)
    resp = await client.post("/v1/chat/completions", json=CHAT, headers=auth)
    assert resp.status_code == 200
