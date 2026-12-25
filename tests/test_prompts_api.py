import asyncio

import pytest
from sqlalchemy import text

from app.core.background import drain
from app.core.database import get_database_engine
from tests.conftest import running_app
from tests.helpers import Upstream, install

SYS = lambda s: [{"role": "system", "content": s}, {"role": "user", "content": "{{q}}"}]  # noqa: E731


async def team(client, **body):
    resp = await client.post("/api/eval/team", json=body)
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}


async def make(client, h, name="qa", content="Answer briefly.", **kw):
    return await client.post("/v1/prompts", json={"name": name, "messages": SYS(content), **kw}, headers=h)


async def test_first_version_is_active_later_ones_are_drafts_until_promoted(client):
    h = await team(client)
    v1 = (await make(client, h)).json()
    v2 = (await make(client, h, content="Answer in verse.")).json()
    assert (v1["version"], v1["active"], v1["variables"]) == (1, True, ["q"])
    assert (v2["version"], v2["active"]) == (2, False)
    info = (await client.get("/v1/prompts/qa", headers=h)).json()
    assert info["active_version"] == 1 and [v["version"] for v in info["versions"]] == [1, 2]


async def test_promote_and_rollback_change_what_requests_use_without_a_deploy(client):
    groq, gemini = Upstream("ok"), Upstream("ok")
    install(client, groq, gemini)
    h = await team(client)
    await make(client, h, content="VERSION ONE")
    await make(client, h, content="VERSION TWO")

    async def used():
        resp = await client.post("/v1/chat/completions", json={"tomato": {"prompt": "qa", "variables": {"q": "hi"}}}, headers=h)
        assert resp.status_code == 200
        sent = (groq.requests + gemini.requests)[-1]["messages"]
        return resp.headers["x-tomato-prompt"], sent[0]["content"], sent[1]["content"]

    assert await used() == ("qa@1", "VERSION ONE", "hi")
    assert (await client.post("/v1/prompts/qa/promote", json={"version": 2}, headers=h)).json() == {"name": "qa", "active_version": 2, "previous_version": 1}
    assert await used() == ("qa@2", "VERSION TWO", "hi")
    await client.post("/v1/prompts/qa/promote", json={"version": 1}, headers=h)  # rollback
    assert (await used())[0] == "qa@1"
    history = (await client.get("/v1/prompts/qa", headers=h)).json()["history"]
    assert [(e["action"], e["version"], e["previous_version"]) for e in history] == [
        ("create", 1, None), ("promote", 1, None), ("create", 2, None), ("promote", 2, 1), ("promote", 1, 2)]


async def test_a_request_can_pin_a_version_and_extra_messages_follow_the_template(client):
    groq = Upstream("ok")
    install(client, groq, Upstream("ok"))
    h = await team(client)
    await make(client, h, content="ONE")
    await make(client, h, content="TWO")
    body = {"tomato": {"prompt": "qa", "version": 2, "variables": {"q": "templated"}}, "messages": [{"role": "user", "content": "follow-up"}]}
    resp = await client.post("/v1/chat/completions", json=body, headers=h)
    assert resp.headers["x-tomato-prompt"] == "qa@2" and resp.headers["x-tomato-provider"] == "groq"
    assert [m["content"] for m in groq.requests[-1]["messages"]] == ["TWO", "templated", "follow-up"]


async def test_versions_are_immutable_even_for_direct_sql(client):
    h = await team(client)
    await make(client, h)
    async with get_database_engine().begin() as conn:
        with pytest.raises(Exception, match="immutable"):
            await conn.execute(text("update prompt_versions set messages = '[]'::jsonb"))
    v = (await client.get("/v1/prompts/qa/versions/1", headers=h)).json()
    assert v["messages"][0]["content"] == "Answer briefly."


async def test_concurrent_creates_get_unique_gapless_versions(client):
    h = await team(client)
    results = await asyncio.gather(*[make(client, h, content=f"v{i}") for i in range(10)])
    assert sorted(r.json()["version"] for r in results) == list(range(1, 11))
    assert sum(1 for r in results if r.json()["active"]) == 1  # exactly one became the initial active version


async def test_errors_are_clear_and_scoped_to_the_team(client):
    a, b = await team(client), await team(client)
    await make(client, a)
    assert (await client.get("/v1/prompts/qa", headers=b)).status_code == 404  # another team's prompt is invisible
    assert (await client.post("/v1/prompts/qa/promote", json={"version": 1}, headers=b)).status_code == 404
    assert (await client.post("/v1/prompts/qa/promote", json={"version": 9}, headers=a)).json()["error"]["code"] == "prompt_not_found"
    assert (await client.get("/v1/prompts/qa/versions/9", headers=a)).status_code == 404
    assert (await make(client, a, name="Bad Name")).json()["error"]["code"] == "invalid_prompt_name"
    # b can reuse the same name independently
    assert (await make(client, b)).json()["version"] == 1
    # chat with an unknown prompt, a missing variable, a bad pinned version, and no messages at all
    chat = lambda body, hh: client.post("/v1/chat/completions", json=body, headers=hh)  # noqa: E731
    assert (await chat({"tomato": {"prompt": "nope"}}, a)).json()["error"]["code"] == "prompt_not_found"
    assert (await chat({"tomato": {"prompt": "qa"}}, a)).json()["error"]["code"] == "prompt_variable_missing"
    assert (await chat({"tomato": {"prompt": "qa", "version": "x", "variables": {"q": 1}}}, a)).json()["error"]["code"] == "invalid_prompt_version"
    assert (await chat({"model": "mock/echo"}, a)).status_code == 400
    assert (await client.get("/v1/prompts")).status_code == 401


async def test_render_endpoint_shows_exactly_what_would_be_sent(client):
    h = await team(client)
    await make(client, h)
    out = (await client.post("/v1/prompts/qa/render", json={"variables": {"q": "why?"}}, headers=h)).json()
    assert out["version"] == 1 and out["messages"][1]["content"] == "why?"


async def test_guardrails_apply_to_rendered_variable_values(client):
    groq = Upstream("ok")
    install(client, groq, Upstream("ok"))
    h = await team(client, blocked_topics=["politics"])
    await make(client, h)
    blocked = await client.post("/v1/chat/completions", json={"tomato": {"prompt": "qa", "variables": {"q": "tell me about politics"}}}, headers=h)
    assert blocked.status_code == 400 and blocked.json()["error"]["code"] == "blocked_topic"
    pii = await client.post("/v1/chat/completions", json={"tomato": {"prompt": "qa", "variables": {"q": "call 9876543210"}}}, headers=h)
    assert pii.status_code == 200 and "9876543210" not in str(groq.requests) and "[PHONE]" in str(groq.requests)


async def test_prompt_version_changes_cache_scope(monkeypatch):
    async with running_app(monkeypatch, CACHE_ENABLED="1") as client:
        groq = Upstream("ok")
        install(client, groq, Upstream("ok"))
        h = await team(client)
        await make(client, h, content="ONE")
        await make(client, h, content="TWO")
        body = lambda v: {"tomato": {"prompt": "qa", "version": v, "variables": {"q": "same question"}}}  # noqa: E731
        seen = []
        for v in (1, 1, 2):
            r = await client.post("/v1/chat/completions", json=body(v), headers=h)
            await drain()
            seen.append(r.headers["x-tomato-cache"])
        assert seen == ["miss", "hit", "miss"]  # a different prompt version never reuses an answer
