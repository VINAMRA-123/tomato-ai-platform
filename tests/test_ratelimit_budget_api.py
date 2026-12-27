import asyncio
import math

import httpx
import pytest

from app.core import redis_client
from app.core.config import get_settings
from app.providers.catalog import build_catalog
from app.services import ratelimit
from app.services import budget as budget_mod
from tests.conftest import running_app
from tests.helpers import (
    USER,
    Slow,
    Upstream,
    budget_counters,
    install,
    ledger_rows,
    set_token_budget,
)

CHAT = {"model": "mock/echo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}


async def new_team(client, **body):
    resp = await client.post("/api/eval/team", json=body)
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}


async def chat(client, headers, body=None):
    return await client.post("/v1/chat/completions", json=body or CHAT, headers=headers)


# ================================================================== rate limit
async def test_rpm_allows_exactly_n_then_429_with_retry_after(client):
    h = await new_team(client, rpm=3)
    codes = [(await chat(client, h)).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    resp = await chat(client, h)
    err = resp.json()["error"]
    assert err["code"] == "rate_limit_exceeded" and err["type"] == "rate_limit_error"
    assert 1 <= int(resp.headers["retry-after"]) <= 60


async def test_rpm_keys_are_independent(client):
    a, b = await new_team(client, rpm=1), await new_team(client, rpm=1)
    assert (await chat(client, a)).status_code == 200
    assert (await chat(client, a)).status_code == 429
    assert (await chat(client, b)).status_code == 200


async def test_rate_limited_request_never_reaches_a_provider(client):
    groq, gemini = Upstream(), Upstream()
    install(client, groq, gemini)
    h = await new_team(client, rpm=1)
    body = {"messages": USER}
    await chat(client, h, body)
    assert (await chat(client, h, body)).status_code == 429
    assert len(groq.requests) + len(gemini.requests) == 1


async def test_rpm_window_slides(monkeypatch):
    async with running_app(monkeypatch, RPM_WINDOW_SECONDS="1") as client:
        h = await new_team(client, rpm=2)
        assert [(await chat(client, h)).status_code for _ in range(3)] == [200, 200, 429]
        await asyncio.sleep(1.15)
        assert (await chat(client, h)).status_code == 200


async def test_rpm_concurrent_burst_admits_exactly_the_limit(client):
    h = await new_team(client, rpm=5)
    results = await asyncio.gather(*[chat(client, h) for _ in range(12)])
    codes = sorted(r.status_code for r in results)
    assert codes == [200] * 5 + [429] * 7


async def test_rate_limiter_fails_open_when_redis_is_down(client, monkeypatch):
    h = await new_team(client, rpm=1)

    def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr(ratelimit, "get_redis_client", broken)
    assert [(await chat(client, h)).status_code for _ in range(3)] == [200, 200, 200]


# ==================================================================== budgets
async def test_zero_budget_is_refused_without_calling_a_provider(client):
    groq, gemini = Upstream(), Upstream()
    install(client, groq, gemini)
    h = await new_team(client, budget_inr=0)
    resp = await chat(client, h, {"messages": USER})
    assert resp.status_code == 429
    err = resp.json()["error"]
    assert err["code"] == "budget_exceeded" and err["type"] == "insufficient_quota" and err["budget_kind"] == "inr"
    assert not groq.requests and not gemini.requests


async def test_accounting_matches_provider_reported_usage(client):
    groq = Upstream()  # reports prompt=4, completion=2
    install(client, groq, Upstream())
    h = await new_team(client, budget_inr=10)
    resp = await chat(client, h, {"messages": USER})
    assert resp.status_code == 200 and resp.json()["usage"]["total_tokens"] == 6
    model = next(m for m in build_catalog(get_settings()) if m.provider == "groq")
    expected = round(4 * model.price_in_inr_per_mtok + 2 * model.price_out_inr_per_mtok)

    (row,) = await ledger_rows()
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (4, 2, 6)
    assert row["cost_micro_inr"] == expected and row["status"] == "settled" and row["provider"] == "groq"
    # the Redis counters hold the real cost, not the reservation
    assert await budget_counters() == (expected, 6)
    assert resp.headers["x-tomato-tokens"] == "6"
    assert resp.headers["x-tomato-cost-inr"] == f"{expected / 1e6:.6f}"


async def test_ledger_sum_matches_counters_after_many_requests(client):
    h = await new_team(client, budget_inr=50)
    for i in range(6):
        assert (await chat(client, h, {**CHAT, "messages": [{"role": "user", "content": "x" * (10 + i * 7)}]})).status_code == 200
    rows = await ledger_rows()
    assert len(rows) == 6
    assert await budget_counters() == (sum(r["cost_micro_inr"] for r in rows), sum(r["total_tokens"] for r in rows))


async def test_token_budget_stops_requests_and_is_never_exceeded(client):
    h = await new_team(client, budget_inr=1000)
    await set_token_budget(60)
    codes, last = [], None
    for _ in range(12):
        last = await chat(client, h)
        codes.append(last.status_code)
    assert codes[0] == 200 and 429 in codes
    assert codes == sorted(codes)  # once refused it stays refused
    err = last.json()["error"]
    assert err["code"] == "budget_exceeded" and err["budget_kind"] == "tokens"
    assert sum(r["total_tokens"] for r in await ledger_rows()) <= 60


async def test_concurrent_requests_cannot_overshoot_the_budget(client):
    """All 20 requests reserve BEFORE any provider answers (a gate holds the answers), so the
    result does not depend on machine speed: settlement cannot hand budget back early."""
    gate = asyncio.Event()

    class Gated(Slow):
        async def __call__(self, request):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                await gate.wait()
                return Upstream.__call__(self, request)
            finally:
                self.in_flight -= 1

    groq, gemini = Gated(), Gated()
    install(client, groq, gemini)
    body = {"messages": USER, "max_tokens": 100}
    candidates = [m for m in build_catalog(get_settings()) if not m.hidden]
    from app.api.routes.chat import _estimate

    est_micro, _ = _estimate({"messages": USER, "max_tokens": 100}, candidates, False)
    fits = 4
    h = await new_team(client, budget_inr=(est_micro * fits + est_micro // 2) / 1e6)

    tasks = [asyncio.create_task(chat(client, h, body)) for _ in range(20)]
    try:
        for _ in range(3000):  # up to 30 s: wait until 16 were refused and 4 are waiting on the provider
            if sum(t.done() for t in tasks) == 20 - fits and groq.in_flight + gemini.in_flight == fits:
                break
            await asyncio.sleep(0.01)
    finally:
        gate.set()
    results = await asyncio.gather(*tasks)
    ok = [r for r in results if r.status_code == 200]
    refused = [r for r in results if r.status_code == 429]
    assert len(ok) == fits and len(refused) == 20 - fits
    assert all(r.json()["error"]["code"] == "budget_exceeded" for r in refused)
    assert groq.max_in_flight + gemini.max_in_flight <= fits
    rows = await ledger_rows()
    assert sum(r["cost_micro_inr"] for r in rows) <= est_micro * fits  # and far below the budget
    # the unused part of each reservation was handed back
    inr, _ = await budget_counters()
    assert inr == sum(r["cost_micro_inr"] for r in rows)


async def test_reservation_is_released_when_every_provider_fails(client):
    install(client, Upstream(status=500), Upstream(status=500))
    h = await new_team(client, budget_inr=5)
    resp = await chat(client, h, {"messages": USER})
    assert resp.status_code == 503
    assert await budget_counters() == (0, 0)
    (row,) = await ledger_rows()
    assert row["status"] == "released" and row["total_tokens"] == 0 and row["cost_micro_inr"] == 0


async def test_reservation_is_released_on_upstream_400(client):
    install(client, Upstream(status=400), Upstream(status=400))
    h = await new_team(client, budget_inr=5)
    assert (await chat(client, h, {"messages": USER})).status_code == 400
    assert await budget_counters() == (0, 0)


async def test_stream_is_settled_from_provider_usage(client):
    install(client, Upstream(), Upstream())
    h = await new_team(client, budget_inr=10)
    resp = await chat(client, h, {"messages": USER, "stream": True})
    assert resp.status_code == 200
    (row,) = await ledger_rows()
    assert (row["prompt_tokens"], row["completion_tokens"]) == (4, 2) and row["status"] == "settled"
    assert (await budget_counters())[1] == 6


async def test_stream_without_usage_falls_back_to_an_estimate(client):
    import json as _json

    def handler(body):
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"index": 0, "delta": {"content": "hello world!"}}]},  # 12 chars
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        raw = "".join(f"data: {_json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=raw.encode())

    install(client, Upstream(handler=handler), Upstream(handler=handler))
    h = await new_team(client, budget_inr=10)
    assert (await chat(client, h, {"messages": USER, "stream": True})).status_code == 200
    (row,) = await ledger_rows()
    assert row["completion_tokens"] == math.ceil(12 / 4)
    assert row["prompt_tokens"] == budget_mod.estimate_tokens(USER)


async def test_counters_are_rebuilt_from_the_ledger_after_redis_loses_them(client):
    h = await new_team(client, budget_inr=10)
    for _ in range(2):
        await chat(client, h)
    before = await ledger_rows()
    await redis_client.get_redis_client().flushdb()  # counters AND auth cache gone
    assert (await chat(client, h)).status_code == 200
    rows = await ledger_rows()
    assert len(rows) == 3
    assert await budget_counters() == (sum(r["cost_micro_inr"] for r in rows), sum(r["total_tokens"] for r in rows))
    assert len(before) == 2


async def test_a_team_that_exhausted_its_budget_stays_blocked_after_a_redis_flush(client):
    h = await new_team(client, budget_inr=0.002)  # fits ~2 tiny mock replies
    first = await chat(client, h)
    assert first.status_code == 200
    await ledger_rows()
    # keep going until blocked
    while (await chat(client, h)).status_code == 200:
        pass
    await redis_client.get_redis_client().flushdb()
    resp = await chat(client, h)
    assert resp.status_code == 429 and resp.json()["error"]["code"] == "budget_exceeded"


async def test_unlimited_team_creates_no_counters_but_is_still_in_the_ledger(client):
    h = await new_team(client)
    assert (await chat(client, h)).status_code == 200
    assert await budget_counters() is None
    (row,) = await ledger_rows()
    assert row["status"] == "settled" and row["total_tokens"] > 0


async def test_limited_team_gets_503_not_a_free_pass_when_redis_is_down(client, monkeypatch):
    """Behaviour change: this used to fail OPEN (200). A limited team must not run untracked."""
    groq, gemini = Upstream(), Upstream()
    install(client, groq, gemini)
    h = await new_team(client, budget_inr=0)  # even a zero budget must not be bypassed

    def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr(budget_mod, "get_redis_client", broken)
    resp = await chat(client, h, {"messages": USER})
    assert resp.status_code == 503
    err = resp.json()["error"]
    assert err["code"] == "budget_unavailable" and err["type"] == "api_error"
    assert resp.headers["retry-after"] == "5"
    assert not groq.requests and not gemini.requests  # nothing was spent


async def test_budgets_are_per_team(client):
    poor, rich = await new_team(client, budget_inr=0), await new_team(client, budget_inr=10)
    assert (await chat(client, poor)).status_code == 429
    assert (await chat(client, rich)).status_code == 200
