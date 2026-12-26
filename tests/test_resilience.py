"""Retries, timeouts, breaker integration, latency routing - through the HTTP API."""

import asyncio
import time

import httpx

from app.core import background
from app.providers.base import ProviderUnavailable
from app.services.completion import _backoff_seconds
from app.services.teams import create_team_with_key
from tests.conftest import running_app
from tests.helpers import USER, Upstream, completion_body, install

CHAT = {"model": "auto", "messages": USER}


async def post(client, key, body=None, **headers):
    return await client.post(
        "/v1/chat/completions", json=body or CHAT, headers={"Authorization": f"Bearer {key}", **headers}
    )


async def breakers(client):
    return (await client.get("/health/breakers")).json()


# ------------------------------------------------------------------ retry + backoff
async def test_5xx_is_retried_on_the_same_provider_then_succeeds(client, auth, api_key):
    calls = {"n": 0}

    def flaky(body):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={"error": {"message": "blip"}})
        return httpx.Response(200, json=completion_body("second try works", body["model"]))

    gemini = Upstream()
    install(client, Upstream(handler=flaky), gemini)
    resp = await post(client, api_key)
    assert resp.status_code == 200 and resp.json()["choices"][0]["message"]["content"] == "second try works"
    assert resp.headers["x-tomato-provider"] == "groq" and resp.headers["x-tomato-attempts"] == "2"
    assert gemini.requests == []


async def test_total_attempts_are_capped_at_three(client, api_key):
    groq, gemini = Upstream(status=500), Upstream(status=500)
    install(client, groq, gemini)
    resp = await post(client, api_key)
    assert resp.status_code == 503
    assert (len(groq.requests), len(gemini.requests)) == (2, 1)  # 3 calls in total
    assert "groq=500, groq=500, gemini=500" in resp.json()["error"]["message"]


async def test_rate_limit_and_auth_errors_are_never_retried(client, api_key):
    for status in (429, 401):
        groq = Upstream(status=status)
        install(client, groq, Upstream())
        assert (await post(client, api_key)).status_code == 200
        assert len(groq.requests) == 1


def test_backoff_grows_exponentially_with_jitter():
    for n, ceiling in [(1, 0.150), (2, 0.300), (3, 0.600)]:
        samples = [_backoff_seconds(150, n) for _ in range(200)]
        assert all(ceiling / 2 <= s <= ceiling for s in samples)
        assert max(samples) > ceiling * 0.9 and min(samples) < ceiling * 0.6  # jitter is real


async def test_backoff_sleep_happens_between_retries(client, api_key, monkeypatch):
    slept: list[float] = []
    real_sleep = asyncio.sleep

    async def spy(seconds):
        slept.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr("app.services.completion.asyncio.sleep", spy)
    install(client, Upstream(status=500), Upstream())
    await post(client, api_key)
    assert len(slept) == 1 and 0 < slept[0] <= 0.001  # base 1ms in tests, jittered


# ------------------------------------------------------------------------ timeouts
async def test_slow_provider_hits_the_total_timeout_and_falls_back(monkeypatch):
    async with running_app(monkeypatch, REQUEST_TIMEOUT_SECONDS="0.2") as c:
        _, key = await create_team_with_key()

        async def hang(body):
            await asyncio.sleep(2)

        install(c, Upstream(handler=hang), Upstream("fast gemini"))
        started = time.perf_counter()
        resp = await post(c, key)
        assert resp.status_code == 200 and resp.headers["x-tomato-provider"] == "gemini"
        assert time.perf_counter() - started < 1.5  # two 0.2s timeouts, nowhere near 2s+


async def test_stream_first_byte_timeout_falls_back(monkeypatch):
    class SlowStart(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(2)
            yield b"data: [DONE]\n\n"

    async with running_app(monkeypatch, FIRST_BYTE_TIMEOUT_SECONDS="0.2") as c:
        _, key = await create_team_with_key()
        slow = Upstream(handler=lambda body: httpx.Response(200, stream=SlowStart()))
        install(c, slow, Upstream("gemini streams"))
        started = time.perf_counter()
        resp = await post(c, key, {**CHAT, "stream": True})
        assert resp.status_code == 200 and resp.headers["x-tomato-provider"] == "gemini"
        assert "gemini streams" in resp.text and time.perf_counter() - started < 1.5


# ---------------------------------------------------------------- breaker via the API
async def test_breaker_opens_skips_the_provider_then_recovers_via_probe(monkeypatch):
    async with running_app(monkeypatch, BREAKER_FAILURE_THRESHOLD="3", BREAKER_COOLDOWN_SECONDS="0.6") as c:
        _, key = await create_team_with_key()
        groq, gemini = Upstream(status=401), Upstream("gemini")  # 401: one attempt per request
        install(c, groq, gemini)

        for _ in range(3):
            assert (await post(c, key)).headers["x-tomato-provider"] == "gemini"
        assert len(groq.requests) == 3
        assert (await breakers(c))["providers"]["groq"]["state"] == "open"

        # While open, groq is not even contacted - even when explicitly pinned.
        resp = await post(c, key, {**CHAT, "model": "groq/openai/gpt-oss-120b"})
        assert resp.headers["x-tomato-provider"] == "gemini" and len(groq.requests) == 3

        # After the cooldown one probe goes through; groq has recovered, so it closes.
        groq.status = 200
        await asyncio.sleep(0.7)
        resp = await post(c, key)
        assert resp.headers["x-tomato-provider"] == "groq" and len(groq.requests) == 4
        assert (await breakers(c))["providers"]["groq"]["state"] == "closed"
        assert (await post(c, key)).headers["x-tomato-provider"] == "groq"


async def test_chaos_failures_open_the_breaker_and_it_heals(monkeypatch):
    async with running_app(monkeypatch, BREAKER_FAILURE_THRESHOLD="3", BREAKER_COOLDOWN_SECONDS="0.5") as c:
        _, key = await create_team_with_key()
        groq, gemini = Upstream("g"), Upstream("m")
        install(c, groq, gemini)
        for _ in range(3):
            resp = await post(c, key, **{"X-Tomato-Chaos": "fail-provider=groq"})
            assert resp.status_code == 200 and resp.headers["x-tomato-provider"] == "gemini"
        assert (await breakers(c))["providers"]["groq"]["state"] == "open"
        assert groq.requests == []  # chaos never reached the real provider

        resp = await post(c, key)  # no chaos header any more
        assert resp.headers["x-tomato-provider"] == "gemini" and groq.requests == []
        await asyncio.sleep(0.6)
        resp = await post(c, key)  # probe succeeds
        assert resp.headers["x-tomato-provider"] == "groq"
        assert (await breakers(c))["providers"]["groq"]["state"] == "closed"


async def test_failed_probe_doubles_the_cooldown(monkeypatch):
    async with running_app(monkeypatch, BREAKER_FAILURE_THRESHOLD="1", BREAKER_COOLDOWN_SECONDS="0.3") as c:
        _, key = await create_team_with_key()
        install(c, Upstream(status=401), Upstream())
        await post(c, key)
        assert (await breakers(c))["providers"]["groq"]["cooldown_ms"] == 300
        await asyncio.sleep(0.4)
        await post(c, key)  # probe fails again
        snap = (await breakers(c))["providers"]["groq"]
        assert snap["state"] == "open" and snap["cooldown_ms"] == 600


async def test_when_every_provider_is_open_the_oldest_is_tried_anyway(monkeypatch):
    async with running_app(monkeypatch, BREAKER_FAILURE_THRESHOLD="1", BREAKER_COOLDOWN_SECONDS="30") as c:
        _, key = await create_team_with_key()
        groq, gemini = Upstream(status=401), Upstream(status=401)
        install(c, groq, gemini)
        assert (await post(c, key)).status_code == 503  # opens groq, then gemini
        assert (await post(c, key)).status_code == 503  # forced attempt on the oldest (groq)
        assert (len(groq.requests), len(gemini.requests)) == (2, 1)

        groq.status = 200
        resp = await post(c, key)
        assert resp.status_code == 200 and resp.headers["x-tomato-provider"] == "groq"
        assert resp.headers["x-tomato-attempts"] == "1"


async def test_midstream_failures_count_against_the_provider(monkeypatch):
    async with running_app(monkeypatch, BREAKER_FAILURE_THRESHOLD="2", BREAKER_COOLDOWN_SECONDS="30") as c:
        _, key = await create_team_with_key()
        body = {"model": "mock/echo", "messages": [{"role": "user", "content": "MOCK_MIDSTREAM_FAIL"}],
                "stream": True}
        for _ in range(2):
            assert (await post(c, key, body)).status_code == 200
        await background.drain()
        assert (await c.app.state.resilience.breaker.snapshot("mock"))["state"] == "open"


# ------------------------------------------------------------------ latency routing
async def test_latency_is_measured_and_exposed(client, api_key):
    install(client, Upstream(), Upstream())
    await post(client, api_key)
    await background.drain()
    measured = (await breakers(client))["latency_ewma_ms"]
    assert set(measured) == {"groq/openai/gpt-oss-120b"} and measured["groq/openai/gpt-oss-120b"] >= 0


async def test_fastest_policy_prefers_measured_latency_over_hints(client, api_key):
    groq, gemini = Upstream("g"), Upstream("m")
    install(client, groq, gemini)
    resp = await post(client, api_key, **{"X-Tomato-Policy": "fastest"})
    assert resp.headers["x-tomato-provider"] == "groq"  # no data yet: static hint says groq

    latency = client.app.state.resilience.latency
    await latency.record("groq/openai/gpt-oss-120b", 900)
    await latency.record("gemini/gemini-3.5-flash-lite", 120)
    resp = await post(client, api_key, **{"X-Tomato-Policy": "fastest"})
    assert resp.headers["x-tomato-provider"] == "gemini"


async def test_ewma_blends_old_and_new_samples(client):
    latency = client.app.state.resilience.latency
    await latency.record("m", 100)
    await latency.record("m", 200)
    assert abs((await latency.get_all())["m"] - 130.0) < 0.01  # 0.7*100 + 0.3*200


async def test_policy_header_overrides_team_policy_and_is_validated(client, api_key):
    install(client, Upstream("g"), Upstream("m"))
    resp = await post(client, api_key, **{"X-Tomato-Policy": "best_quality"})
    assert resp.headers["x-tomato-provider"] == "gemini"
    bad = await post(client, api_key, **{"X-Tomato-Policy": "cheapest-ish"})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_policy"


# ------------------------------------------------------------------- misc plumbing
async def test_background_tasks_swallow_errors_and_can_be_drained():
    async def boom():
        raise RuntimeError("bookkeeping failed")

    background.spawn(boom())
    await background.drain()  # must not raise


def test_chaos_failure_is_not_retryable():
    from app.providers.base import ChaosFailure

    assert ChaosFailure("groq", "x").retry_same is False and ChaosFailure("groq", "x").outcome() == "chaos"
    assert ProviderUnavailable("groq", "x").retry_same is True


async def test_mock_latency_setting_delays_the_provider():
    import time

    from app.providers.mock import MockProvider

    body = {"model": "mock/echo", "messages": [{"role": "user", "content": "hi"}]}
    t = time.perf_counter()
    await MockProvider(0).complete(body)
    fast = time.perf_counter() - t
    t = time.perf_counter()
    await MockProvider(150).complete(body)
    assert time.perf_counter() - t >= 0.14 > fast


async def test_drain_ignores_tasks_left_over_from_a_closed_event_loop():
    """A previous test's loop can die with a task pending; drain() must not wait on it forever."""
    import asyncio
    import threading

    from app.core import background

    holder = {}

    def abandon():  # a separate thread so we may run a second event loop
        loop = asyncio.new_event_loop()
        holder["task"] = loop.create_task(asyncio.sleep(3600))
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()  # closed with the task still pending

    t = threading.Thread(target=abandon)
    t.start()
    t.join()
    background._tasks.add(holder["task"])
    await asyncio.wait_for(background.drain(), timeout=2)
    assert holder["task"] not in background._tasks
