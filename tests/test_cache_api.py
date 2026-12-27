import asyncio

import httpx
import pytest
from sqlalchemy import text

from app.core.background import drain
from app.core.database import get_database_engine
from app.services.cache import SemanticCache
from app.services.embedder import HashEmbedder
from tests.conftest import parse_sse, running_app
from tests.helpers import Upstream, budget_counters, install, ledger_rows, set_team_policy, trace_rows

Q = "What is the capital of France?"


@pytest.fixture
async def cclient(monkeypatch):
    async with running_app(monkeypatch, CACHE_ENABLED="1") as c:
        yield c


async def team(client, **body):
    resp = await client.post("/api/eval/team", json=body)
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}


async def ask(client, headers, text_=Q, **extra):
    body = {"messages": [{"role": "user", "content": text_}], **extra}
    hdrs = {**headers, **extra.pop("headers", {})} if "headers" in extra else headers
    body.pop("headers", None)
    resp = await client.post("/v1/chat/completions", json=body, headers=hdrs)
    await drain()  # cache stores happen in the background
    return resp


def answer(resp):
    return resp.json()["choices"][0]["message"]["content"]


async def test_second_identical_question_is_served_from_cache(cclient):
    groq, gemini = Upstream("Paris."), Upstream("Paris.")
    install(cclient, groq, gemini)
    h = await team(cclient)
    first = await ask(cclient, h)
    second = await ask(cclient, h)
    assert first.headers["x-tomato-cache"] == "miss" and second.headers["x-tomato-cache"] == "hit"
    assert answer(first) == answer(second) == "Paris."
    assert len(groq.requests) + len(gemini.requests) == 1  # the provider was called once
    assert second.headers["x-tomato-attempts"] == "0" and second.headers["x-tomato-cache-similarity"] == "1.0000"
    assert second.json()["id"] != first.json()["id"]


async def test_near_duplicate_hits_and_unrelated_question_misses(cclient):
    groq = Upstream("Paris.")
    install(cclient, groq, Upstream("Paris."))
    h = await team(cclient)
    await set_team_policy(cache_threshold=0.7)
    await ask(cclient, h, Q)
    near = await ask(cclient, h, "what is the capital city of France")
    far = await ask(cclient, h, "How do I bake sourdough bread at home?")
    assert near.headers["x-tomato-cache"] == "hit" and 0.7 <= float(near.headers["x-tomato-cache-similarity"]) < 1.0
    assert far.headers["x-tomato-cache"] == "miss"


async def test_strict_default_threshold_does_not_serve_loose_matches(cclient):
    install(cclient, Upstream("Paris."), Upstream("Paris."))
    h = await team(cclient)  # default threshold 0.95
    await ask(cclient, h, Q)
    other = await ask(cclient, h, "capital of France")
    assert other.headers["x-tomato-cache"] == "miss"


async def test_teams_never_share_cache_entries(cclient):
    groq = Upstream("Paris.")
    install(cclient, groq, Upstream("Paris."))
    a, b = await team(cclient), await team(cclient)
    await ask(cclient, a)
    assert (await ask(cclient, b)).headers["x-tomato-cache"] == "miss"
    assert (await ask(cclient, a)).headers["x-tomato-cache"] == "hit"


async def test_different_numbers_are_never_served_the_same_answer(cclient):
    install(cclient, Upstream("ok"), Upstream("ok"))
    h = await team(cclient)
    await set_team_policy(cache_threshold=0.5)
    await ask(cclient, h, "Please refund order 1234 today")
    assert (await ask(cclient, h, "Please refund order 5678 today")).headers["x-tomato-cache"] == "miss"
    await ask(cclient, h, "Can I cancel my subscription")
    assert (await ask(cclient, h, "Can I not cancel my subscription")).headers["x-tomato-cache"] == "miss"


async def test_different_system_prompt_or_parameters_do_not_share_entries(cclient):
    install(cclient, Upstream("a"), Upstream("a"))
    h = await team(cclient)
    sys1 = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": Q}]}
    sys2 = {"messages": [{"role": "system", "content": "Be poetic."}, {"role": "user", "content": Q}]}
    seen = []
    for body in (sys1, sys1, sys2):
        resp = await cclient.post("/v1/chat/completions", json=body, headers=h)
        await drain()
        seen.append(resp.headers["x-tomato-cache"])
    assert seen == ["miss", "hit", "miss"]  # sys2 missed although sys1 was cached
    assert (await ask(cclient, h, Q, temperature=0.9)).headers["x-tomato-cache"] == "miss"
    assert (await ask(cclient, h, Q, max_tokens=7)).headers["x-tomato-cache"] == "miss"


async def test_cache_hit_is_free_and_recorded_in_the_ledger(cclient):
    install(cclient, Upstream("Paris."), Upstream("Paris."))
    h = await team(cclient, budget_inr=10)
    await ask(cclient, h)
    spent = await budget_counters()
    await ask(cclient, h)
    assert len(await ledger_rows()) == 2
    assert await budget_counters() == spent  # nothing was spent by the hit
    async with get_database_engine().connect() as conn:
        hits = (await conn.execute(text("select cost_micro_inr, total_tokens from usage_ledger where cache_hit"))).all()
    assert hits == [(0, 0)]


async def test_an_exhausted_budget_is_refused_even_when_the_answer_is_cached(cclient):
    install(cclient, Upstream("Paris."), Upstream("Paris."))
    h = await team(cclient, budget_inr=10)
    await ask(cclient, h)
    await set_team_policy(budget_inr=0)
    resp = await ask(cclient, h)
    assert resp.status_code == 429 and resp.json()["error"]["code"] == "budget_exceeded"


async def test_streaming_miss_is_stored_and_later_served_as_a_stream(cclient):
    groq = Upstream("Paris is the capital.")
    install(cclient, groq, Upstream("Paris is the capital."))
    h = await team(cclient)
    miss = await ask(cclient, h, stream=True)
    assert miss.headers["x-tomato-cache"] == "miss"
    hit = await ask(cclient, h, stream=True)
    assert hit.headers["x-tomato-cache"] == "hit" and hit.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(hit.text)
    assert events[-1] == "[DONE]"
    text_ = "".join(e["choices"][0]["delta"].get("content") or "" for e in events if isinstance(e, dict) and e.get("choices"))
    assert text_ == "Paris is the capital." and len(groq.requests) == 1
    assert (await ask(cclient, h)).headers["x-tomato-cache"] == "hit"  # non-stream request hits the stream-filled entry


async def test_things_that_must_never_be_cached(cclient):
    groq, gemini = Upstream("Paris."), Upstream("Paris.")
    install(cclient, groq, gemini)
    calls = lambda: len(groq.requests) + len(gemini.requests)  # noqa: E731
    h = await team(cclient)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]

    await ask(cclient, h, tools=tools)
    await ask(cclient, h, tools=tools)
    assert calls() == 2  # tool requests always reach a provider

    await ask(cclient, h)  # fills the cache
    before = calls()
    bypass = await cclient.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": Q}]}, headers={**h, "X-Tomato-Cache": "bypass"})
    assert "x-tomato-cache" not in bypass.headers and calls() == before + 1

    chaos = await cclient.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": Q}]}, headers={**h, "X-Tomato-Chaos": "fail-provider=groq"})
    assert chaos.status_code == 200 and chaos.headers["x-tomato-provider"] == "gemini"  # really failed over
    assert "x-tomato-cache" not in chaos.headers and calls() == before + 2

    assert {r["cache"] for r in await trace_rows(cclient)} >= {"bypass", "miss"}


async def test_truncated_and_error_replies_are_not_cached(cclient):
    def truncated(body):
        return httpx.Response(200, json={"id": "x", "model": "m", "choices": [{"index": 0, "message": {"role": "assistant", "content": "Par"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    install(cclient, Upstream(handler=truncated), Upstream(handler=truncated))
    h = await team(cclient)
    await ask(cclient, h)
    assert (await ask(cclient, h)).headers["x-tomato-cache"] == "miss"


async def test_team_can_turn_the_cache_off(cclient):
    groq = Upstream("Paris.")
    install(cclient, groq, Upstream("Paris."))
    h = await team(cclient)
    await set_team_policy(cache_enabled=False)
    await ask(cclient, h)
    second = await ask(cclient, h)
    assert "x-tomato-cache" not in second.headers and len(groq.requests) == 2


async def test_entries_expire_after_the_team_ttl(cclient):
    """Driven by an injected clock instead of sleeping: a slow machine cannot make it flaky."""
    import time

    clock = {"now": time.time()}
    cclient.app.state.cache.clock = lambda: clock["now"]
    install(cclient, Upstream("Paris."), Upstream("Paris."))
    h = await team(cclient)
    await set_team_policy(cache_ttl_s=60)
    await ask(cclient, h)
    clock["now"] += 59  # still inside the TTL
    assert (await ask(cclient, h)).headers["x-tomato-cache"] == "hit"
    clock["now"] += 2  # 61 s after it was stored
    assert (await ask(cclient, h)).headers["x-tomato-cache"] == "miss"


async def test_only_redacted_text_is_stored_and_pii_variants_share_an_entry(cclient):
    groq = Upstream("Noted.")
    install(cclient, groq, Upstream("Noted."))
    h = await team(cclient)
    await ask(cclient, h, "Please call me on 9876543210 about my order")
    again = await ask(cclient, h, "Please call me on 9123456780 about my order")
    assert again.headers["x-tomato-cache"] == "hit"  # same question once PII is removed
    async with get_database_engine().connect() as conn:
        stored = (await conn.execute(text("select query_text, response::text from cache_entries"))).all()
    assert len(stored) == 1 and "9876543210" not in "".join(stored[0]) and "[PHONE]" in stored[0][0]


async def test_entries_survive_a_restart_through_the_database(cclient):
    install(cclient, Upstream("Paris."), Upstream("Paris."))
    h = await team(cclient)
    await ask(cclient, h)
    fresh = SemanticCache(HashEmbedder())
    assert await fresh.warm() == 1
    from app.services.cache import make_scope

    scope = make_scope("auto", {"messages": [{"role": "user", "content": Q}], "max_tokens": 1024})
    team_id = next(iter(fresh._per_team))
    hit = await fresh.lookup(team_id, scope, Q, 0.95)
    assert hit and hit.response["choices"][0]["message"]["content"] == "Paris."
