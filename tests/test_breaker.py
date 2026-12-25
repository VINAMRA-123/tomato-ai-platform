"""Circuit-breaker state machine against a real Redis (Lua scripts included)."""

import asyncio

from app.services import breaker as breaker_module
from app.services.breaker import BreakerConfig, CircuitBreaker


def make(**kw) -> CircuitBreaker:
    cfg = dict(failure_threshold=3, window_s=5.0, cooldown_s=0.3, max_cooldown_s=1.0, probe_ttl_s=0.5)
    cfg.update(kw)
    return CircuitBreaker(BreakerConfig(**cfg))


async def fail(cb, n, provider="p", **kw):
    return [await cb.record_failure(provider, **kw) for _ in range(n)]


async def test_stays_closed_below_threshold_then_opens(client):
    cb = make()
    assert await fail(cb, 2) == ["counted", "counted"]
    assert await cb.allow("p") == "allow"
    assert await cb.record_failure("p") == "opened"
    assert await cb.allow("p") == "deny"
    assert (await cb.snapshot("p"))["state"] == "open"


async def test_failures_outside_the_window_do_not_count(client):
    cb = make(window_s=0.3)
    await fail(cb, 2)
    await asyncio.sleep(0.4)
    assert await cb.record_failure("p") == "counted"
    assert (await cb.snapshot("p"))["state"] == "closed"


async def test_providers_are_independent(client):
    cb = make(failure_threshold=1)
    await cb.record_failure("a")
    assert await cb.allow("a") == "deny"
    assert await cb.allow("b") == "allow"


async def test_after_cooldown_exactly_one_probe_is_allowed(client):
    cb = make(failure_threshold=1)
    await cb.record_failure("p")
    assert await cb.allow("p") == "deny"
    await asyncio.sleep(0.35)
    assert await cb.allow("p") == "probe"
    assert await cb.allow("p") == "deny"
    assert (await cb.snapshot("p"))["state"] == "half_open"


async def test_twenty_concurrent_callers_produce_a_single_probe(client):
    # The Redis calls take ~2.4 seconds in this test environment.
    # Keep the lease longer than the entire concurrent burst.
    cb = make(failure_threshold=1, probe_ttl_s=5.0)
    await cb.record_failure("p")
    await asyncio.sleep(0.35)
    verdicts = await asyncio.gather(*[cb.allow("p") for _ in range(20)])
    assert verdicts.count("probe") == 1
    assert verdicts.count("deny") == 19


async def test_successful_probe_closes_and_resets_cooldown(client):
    cb = make(failure_threshold=1)
    await cb.record_failure("p")
    await asyncio.sleep(0.35)
    assert await cb.allow("p") == "probe"
    assert await cb.record_success("p", is_probe=True) == "closed"
    snap = await cb.snapshot("p")
    assert snap["state"] == "closed" and snap["cooldown_ms"] == 300
    assert snap["open_until_ms"] is None
    assert await cb.allow("p") == "allow"


async def test_failed_probe_reopens_with_doubled_cooldown_up_to_the_cap(client):
    cb = make(failure_threshold=1)  # base 300ms, cap 1000ms
    await cb.record_failure("p")
    expected = [600, 1000, 1000]

    for want in expected:
        await asyncio.sleep((await cb.snapshot("p"))["cooldown_ms"] / 1000 + 0.05)
        assert await cb.allow("p") == "probe"
        assert await cb.record_failure("p", is_probe=True) == "reopened"
        snap = await cb.snapshot("p")
        assert snap["state"] == "open" and snap["cooldown_ms"] == want
        assert await cb.allow("p") == "deny"


async def test_probe_that_never_reports_back_expires(client):
    cb = make(failure_threshold=1, probe_ttl_s=0.2)
    await cb.record_failure("p")
    await asyncio.sleep(0.35)
    assert await cb.allow("p") == "probe"
    assert await cb.allow("p") == "deny"
    await asyncio.sleep(0.25)
    assert await cb.allow("p") == "probe"


async def test_stray_results_do_not_corrupt_state(client):
    cb = make(failure_threshold=1)
    await cb.record_failure("p")
    assert await cb.record_failure("p") == "ignored"
    await asyncio.sleep(0.35)
    await cb.allow("p")
    assert await cb.record_failure("p", is_probe=False) == "ignored"
    assert await cb.record_success("p", is_probe=False) == "noop"
    assert (await cb.snapshot("p"))["state"] == "half_open"


async def test_fails_open_when_redis_is_unavailable(client, monkeypatch):
    def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr(breaker_module, "get_redis_client", broken)
    cb = make()
    assert await cb.allow("p") == "allow"
    assert await cb.record_failure("p") == "error"
    assert await cb.record_success("p", True) == "error"
    assert (await cb.snapshot("p"))["state"] == "unknown"
