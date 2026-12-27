import json

import pytest
from sqlalchemy import text

from app.core import redis_client
from app.core.background import drain
from app.core.database import get_database_engine
from app.services import traces as traces_mod
from tests.conftest import running_app
from tests.helpers import Upstream, install, ledger_rows, settle_background, trace_rows

CHAT = {"model": "mock/echo", "messages": [{"role": "user", "content": "super secret prompt text"}], "max_tokens": 10}


async def team(client, **body):
    resp = await client.post("/api/eval/team", json=body)
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}


async def chat(client, h, body=None):
    return await client.post("/v1/chat/completions", json=body or CHAT, headers=h)


# ================================================================== traces
async def test_successful_request_is_traced_with_matching_numbers(client):
    h = await team(client, budget_inr=10)
    resp = await chat(client, h)
    (row,) = await trace_rows(client)
    (ledger,) = await ledger_rows()
    assert row["request_id"] == resp.headers["x-request-id"] and row["status"] == 200
    assert (row["provider"], row["model"], row["stream"], row["attempts"]) == ("mock", "mock/echo", False, 1)
    assert row["prompt_tokens"] + row["completion_tokens"] == ledger["total_tokens"] == resp.json()["usage"]["total_tokens"]
    assert row["cost_micro_inr"] == ledger["cost_micro_inr"] > 0
    assert row["latency_ms"] >= 0 and 0 <= row["overhead_ms"] <= row["latency_ms"] + 1


async def test_traces_never_contain_prompt_or_reply_text(client):
    h = await team(client)
    await chat(client, h)
    await settle_background(client)
    async with get_database_engine().connect() as conn:
        dump = (await conn.execute(text("select t::text from traces t"))).scalar_one()
    assert "super secret" not in dump and "mock reply" not in dump
    entries = await redis_client.get_redis_client().xrange(traces_mod.STREAM)
    assert "super secret" not in json.dumps(entries)


async def test_failed_and_refused_requests_are_traced_with_their_error_code(client):
    a = await team(client, rpm=1)
    b = await team(client, budget_inr=0)
    c = await team(client, blocked_topics=["politics"])
    await chat(client, a)
    await chat(client, a)  # rate limited
    await chat(client, b)  # budget
    await chat(client, c, {**CHAT, "messages": [{"role": "user", "content": "tell me about politics"}]})
    await chat(client, a, {"model": "mock/echo", "messages": []})  # invalid body: rejected before the handler
    rows = await trace_rows(client)
    codes = sorted((r["status"], r["error_code"]) for r in rows)
    assert codes == [(200, None), (400, "blocked_topic"), (429, "budget_exceeded"), (429, "rate_limit_exceeded")]


async def test_provider_failure_is_traced_as_a_503(client):
    install(client, Upstream(status=500), Upstream(status=500))
    h = await team(client)
    await chat(client, h, {"messages": [{"role": "user", "content": "hi"}]})
    (row,) = await trace_rows(client)
    assert (row["status"], row["error_code"]) == (503, "all_providers_failed")


async def test_streaming_request_is_traced_with_ttfb_and_tokens(client):
    h = await team(client)
    resp = await chat(client, h, {**CHAT, "stream": True, "stream_options": {"include_usage": True}})
    assert resp.status_code == 200
    (row,) = await trace_rows(client)
    assert row["stream"] is True and row["ttfb_ms"] is not None and row["status"] == 200
    assert row["prompt_tokens"] > 0 and row["completion_tokens"] > 0 and row["cost_micro_inr"] > 0


async def test_requests_are_not_slowed_by_a_dead_trace_pipeline(client, monkeypatch):
    def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr(traces_mod, "get_redis_client", broken)
    h = await team(client)
    assert (await chat(client, h)).status_code == 200
    await drain()  # the failed XADD is swallowed in the background


async def test_worker_is_idempotent_and_skips_garbage_without_blocking_good_rows(client):
    h = await team(client)
    await chat(client, h)
    await drain()
    r = redis_client.get_redis_client()
    (_, fields), = await r.xrange(traces_mod.STREAM)
    await r.xadd(traces_mod.STREAM, fields)  # duplicate delivery of the same request
    await r.xadd(traces_mod.STREAM, {"d": "{not json"})  # poison message
    await client.app.state.trace_worker.flush()
    assert len(await trace_rows(client)) == 1
    pending = await r.xpending(traces_mod.STREAM, traces_mod.GROUP)
    assert pending["pending"] == 0  # everything acknowledged


async def test_entries_read_by_a_crashed_worker_are_reclaimed(client):
    worker = client.app.state.trace_worker
    await worker.stop()  # no live consumer: we play the crashed one by hand
    await worker._ensure_group()
    h = await team(client)
    await chat(client, h)
    await drain()
    r = redis_client.get_redis_client()
    got = await r.xreadgroup(traces_mod.GROUP, "dead-worker", {traces_mod.STREAM: ">"}, count=10)
    assert got  # the dead worker read it ... and never acknowledged it
    assert (await r.xpending(traces_mod.STREAM, traces_mod.GROUP))["pending"] == 1
    async with get_database_engine().connect() as conn:
        assert (await conn.execute(text("select count(*) from traces"))).scalar_one() == 0
    await worker.reclaim_abandoned(min_idle_ms=0)
    await worker.flush()
    assert len(await trace_rows(client)) == 1
    assert (await r.xpending(traces_mod.STREAM, traces_mod.GROUP))["pending"] == 0


async def test_worker_survives_redis_losing_its_consumer_group(client):
    h = await team(client)
    await redis_client.get_redis_client().flushdb()  # stream and group vanish
    await chat(client, h)
    assert len(await trace_rows(client)) == 1


async def test_stream_is_capped(monkeypatch):
    async with running_app(monkeypatch, TRACE_STREAM_MAXLEN="10", TRACES_ENABLED="1") as client:
        worker = client.app.state.trace_worker
        await worker.stop()  # no consumer: the stream can only grow
        h = await team(client)
        for _ in range(40):
            await chat(client, h)
        await drain()
        length = await redis_client.get_redis_client().xlen(traces_mod.STREAM)
        assert length < 40  # approximate trimming kicked in


# ================================================================ dashboard
async def seed_latencies(client, values, team_name="seeded", status=200):
    async with get_database_engine().begin() as conn:
        team_id = (await conn.execute(text("insert into teams (name) values (:n) on conflict (name) do update set name = excluded.name returning id"), {"n": team_name})).scalar_one()
        for i, ms in enumerate(values):
            await conn.execute(
                text("insert into traces (request_id, team_id, status, latency_ms, provider, cost_micro_inr, prompt_tokens, completion_tokens, cache) "
                     "values (:r, :t, :s, :l, 'groq', 1000, 3, 4, 'miss')"),
                {"r": f"seed-{team_name}-{status}-{i}", "t": team_id, "s": status, "l": ms},
            )


async def test_percentiles_error_rate_and_spend_are_computed_correctly(client):
    await seed_latencies(client, [10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    await seed_latencies(client, [5000, 5000], status=503)  # errors must not skew the latency percentiles
    body = (await client.get("/api/dashboard/summary?window_minutes=60")).json()
    o = body["overall"]
    assert o["requests"] == 12 and o["errors"] == 2 and o["error_rate"] == round(2 / 12, 4)
    assert o["p50"] == 55.0 and o["p95"] == 95.5 and o["p99"] == 99.1
    assert o["spend_inr"] == 0.012 and o["tokens"] == 84
    team_row = body["teams"][0]
    assert team_row["team"] == "seeded" and team_row["requests"] == 12 and team_row["p95"] == 95.5
    assert body["providers"][0]["provider"] == "groq"
    assert body["errors"] == [{"error": "http_503", "count": 2}]


async def test_summary_reflects_live_traffic_per_team_and_cache_rate(client):
    a, b = await team(client, budget_inr=10), await team(client, budget_inr=0)
    for _ in range(3):
        await chat(client, a)
    await chat(client, b)
    await settle_background(client)
    body = (await client.get("/api/dashboard/summary")).json()
    assert body["overall"]["requests"] == 4 and body["overall"]["errors"] == 1
    by_team = {t["team"]: t for t in body["teams"]}
    assert len(by_team) == 2
    ok = next(t for t in by_team.values() if t["requests"] == 3)
    assert ok["error_rate"] == 0 and ok["spend_inr"] > 0 and ok["p95"] is not None
    assert body["overall"]["overhead_p95"] is not None
    assert sum(point["requests"] for point in body["series"]) == 4


async def test_cache_hit_rate_appears_on_the_dashboard(monkeypatch):
    async with running_app(monkeypatch, CACHE_ENABLED="1") as client:
        h = await team(client)
        for _ in range(3):
            await chat(client, h)
            await drain()
        body = (await client.get("/api/dashboard/summary")).json() if await settle_background(client) is None else None
        assert body["overall"]["cache_hits"] == 2 and body["overall"]["cacheable"] == 3
        assert body["overall"]["cache_hit_rate"] == round(2 / 3, 4)


async def test_recent_requests_and_page(client):
    h = await team(client)
    await chat(client, h)
    await settle_background(client)
    recent = (await client.get("/api/dashboard/recent?limit=5")).json()["requests"]
    assert len(recent) == 1 and recent[0]["status"] == 200 and recent[0]["provider"] == "mock"
    page = await client.get("/dashboard")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"] and "Tomato" in page.text
    assert "/api/dashboard/summary" in page.text


async def test_dashboard_token_is_enforced_when_configured(monkeypatch):
    async with running_app(monkeypatch, DASHBOARD_TOKEN="s3cret") as client:
        for url in ("/dashboard", "/api/dashboard/summary", "/api/dashboard/recent"):
            assert (await client.get(url)).status_code == 401
        assert (await client.get("/api/dashboard/summary?token=wrong")).status_code == 401
        assert (await client.get("/api/dashboard/summary?token=s3cret")).status_code == 200
        assert (await client.get("/api/dashboard/summary", headers={"Authorization": "Bearer s3cret"})).status_code == 200
        assert (await client.get("/dashboard?token=s3cret")).status_code == 200


async def test_empty_dashboard_does_not_crash(client):
    body = (await client.get("/api/dashboard/summary")).json()
    assert body["overall"]["requests"] == 0 and body["overall"]["error_rate"] == 0.0
    assert body["overall"]["p50"] is None and body["teams"] == []
