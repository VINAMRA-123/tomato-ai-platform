"""Budget enforcement under failure and concurrency: it must fail CLOSED for limited teams."""

import asyncio

import pytest
from sqlalchemy import text

from app.core import redis_client
from app.core.background import drain
from app.core.database import get_database_engine
from app.core.errors import GatewayError
from app.services import budget as budget_mod
from app.services.auth import AuthContext
from app.services.budget import MICRO, BudgetManager
from tests.helpers import USER, Slow, Upstream, budget_counters, install, ledger_rows, set_token_budget

CHAT = {"model": "mock/echo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}


async def new_team(client, **body):
    resp = await client.post("/api/eval/team", json=body)
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}


async def chat(client, headers, body=None):
    return await client.post("/v1/chat/completions", json=body or CHAT, headers=headers)


async def make_team_id() -> str:
    async with get_database_engine().begin() as conn:
        return str((await conn.execute(text("insert into teams (name) values (gen_random_uuid()::text) returning id"))).scalar_one())


def ctx(team_id: str, inr: float | None = None, tokens: int | None = None) -> AuthContext:
    return AuthContext(team_id, "t", "00000000-0000-0000-0000-000000000000", 60, "cheapest", [], inr, tokens)


async def put_settled_spend(team_id: str, inr_micro: int, tokens: int, request_id: str = "r-old") -> None:
    async with get_database_engine().begin() as conn:
        await conn.execute(
            text(
                "insert into usage_ledger (request_id, team_id, prompt_tokens, completion_tokens, total_tokens, "
                "cost_micro_inr, status) values (:r, cast(:t as uuid), 0, :tt, :tt, :c, 'settled')"
            ),
            {"r": request_id, "t": team_id, "tt": tokens, "c": inr_micro},
        )


async def read_counters(team_id: str) -> tuple[int, int]:
    r = redis_client.get_redis_client()
    inr_key, tok_key = BudgetManager.keys(team_id)
    return int(await r.get(inr_key)), int(await r.get(tok_key))


def redis_down(monkeypatch):
    def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr(budget_mod, "get_redis_client", broken)


# ------------------------------------------------------------ redis unavailable
async def test_redis_down_during_reservation_is_a_503(client, monkeypatch):
    team = await make_team_id()
    redis_down(monkeypatch)
    with pytest.raises(GatewayError) as info:
        await BudgetManager().reserve(ctx(team, inr=5), 1000, 10)
    assert (info.value.status_code, info.value.code) == (503, "budget_unavailable")
    assert info.value.headers["Retry-After"] == "5"


async def test_redis_script_error_during_reservation_is_a_503(client, monkeypatch):
    team = await make_team_id()
    manager = BudgetManager()

    def exploding_script(name, source):
        async def run(**kw):
            raise RuntimeError("NOSCRIPT or any other redis error")

        return run

    monkeypatch.setattr(manager, "_script", exploding_script)
    with pytest.raises(GatewayError) as info:
        await manager.reserve(ctx(team, tokens=100), 0, 10)
    assert info.value.code == "budget_unavailable"


async def test_redis_failing_during_initialisation_is_a_503_and_leaves_no_half_seeded_counter(client, monkeypatch):
    team = await make_team_id()
    manager = BudgetManager()
    real = redis_client.get_redis_client()

    class SetFails:  # reads and scripts work; writing the seeded counter fails
        def __getattr__(self, name):
            return getattr(real, name)

        async def set(self, *a, **k):
            raise ConnectionError("redis dropped during SET")

    monkeypatch.setattr(budget_mod, "get_redis_client", lambda: SetFails())
    monkeypatch.setattr(manager, "_script", lambda name, src: real.register_script(src))
    with pytest.raises(GatewayError) as info:
        await manager.reserve(ctx(team, inr=5), 1000, 10)
    assert info.value.code == "budget_unavailable"
    assert await real.exists(*BudgetManager.keys(team)) == 0


async def test_database_failing_during_initialisation_is_a_503(client, monkeypatch):
    team = await make_team_id()

    def broken_engine():
        raise ConnectionError("postgres down")

    monkeypatch.setattr(budget_mod, "get_database_engine", broken_engine)
    with pytest.raises(GatewayError) as info:
        await BudgetManager().reserve(ctx(team, inr=5), 1000, 10)
    assert (info.value.status_code, info.value.code) == (503, "budget_unavailable")


async def test_chat_returns_503_and_never_calls_a_provider_when_the_ledger_cannot_be_read(client, monkeypatch):
    groq, gemini = Upstream(), Upstream()
    install(client, groq, gemini)
    h = await new_team(client, budget_inr=10)
    await redis_client.get_redis_client().flushdb()  # no counters: the next request must seed from the ledger

    def broken_engine():
        raise ConnectionError("db down")

    monkeypatch.setattr(budget_mod, "get_database_engine", broken_engine)
    resp = await chat(client, h, {"messages": USER})
    assert resp.status_code == 503 and resp.json()["error"]["code"] == "budget_unavailable"
    assert not groq.requests and not gemini.requests


async def test_unlimited_team_is_unaffected_when_redis_budget_store_is_down(client, monkeypatch):
    h = await new_team(client)  # no limits
    redis_down(monkeypatch)
    assert (await chat(client, h)).status_code == 200
    res = await BudgetManager().reserve(ctx(await make_team_id()), 1000, 10)
    assert res.tracked is False


async def test_a_genuinely_exhausted_budget_is_still_429_not_503(client):
    h = await new_team(client, budget_inr=0)
    resp = await chat(client, h)
    assert resp.status_code == 429 and resp.json()["error"]["code"] == "budget_exceeded"


# ---------------------------------------------------------------- concurrency
async def test_concurrent_first_reservations_all_count_and_none_overwrite_another(client):
    team = await make_team_id()
    await put_settled_spend(team, inr_micro=700_000, tokens=70)  # existing usage that seeding must include
    manager = BudgetManager()
    a = ctx(team, inr=100, tokens=10_000)
    results = await asyncio.gather(*[manager.reserve(a, 1000 + i, 10) for i in range(30)])
    assert all(r.tracked for r in results)
    inr, tok = await read_counters(team)
    assert inr == 700_000 + sum(1000 + i for i in range(30))
    assert tok == 70 + 30 * 10


async def test_seeding_counts_reservations_that_are_in_flight_but_not_yet_in_the_ledger(client):
    team = await make_team_id()
    await put_settled_spend(team, inr_micro=500_000, tokens=50)
    manager = BudgetManager()
    a = ctx(team, inr=100, tokens=10_000)
    first = await manager.reserve(a, 2000, 20)  # holds a reservation, ledger row not written yet
    await redis_client.get_redis_client().delete(*BudgetManager.keys(team))  # counters expire / Redis flushed
    second = await manager.reserve(a, 3000, 30)  # forces a rebuild
    assert first.tracked and second.tracked
    assert await read_counters(team) == (500_000 + 2000 + 3000, 50 + 20 + 30)  # the in-flight one was not forgotten
    manager.forget(first)
    manager.forget(second)
    assert manager._inflight == {}


async def test_settlement_after_a_rebuild_does_not_corrupt_the_counter(client):
    team = await make_team_id()
    manager = BudgetManager()
    a = ctx(team, inr=100, tokens=10_000)
    res = await manager.reserve(a, 5000, 50)
    await redis_client.get_redis_client().delete(*BudgetManager.keys(team))
    other = await manager.reserve(a, 1000, 10)  # rebuild: counter = 0 ledger + 5000 + 1000 in flight
    await manager.adjust(res, 1200, 12)  # the first request really cost less than reserved
    assert await read_counters(team) == (1200 + 1000, 12 + 10)
    await manager.adjust(other, 0, 0)  # released
    assert await read_counters(team) == (1200, 12)


async def test_concurrent_requests_cannot_exceed_the_inr_budget_even_on_first_use(client):
    team = await make_team_id()
    manager = BudgetManager()
    a = ctx(team, inr=0.010)  # 10_000 micro-rupees; each request reserves 3_000 -> exactly 3 fit
    results = await asyncio.gather(*[manager.reserve(a, 3000, 1) for _ in range(20)], return_exceptions=True)
    ok = [r for r in results if not isinstance(r, Exception)]
    refused = [r for r in results if isinstance(r, GatewayError)]
    assert len(ok) == 3 and len(refused) == 17
    assert all(e.status_code == 429 and e.extra["budget_kind"] == "inr" for e in refused)
    assert (await read_counters(team))[0] == 9000 <= 0.010 * MICRO


async def test_concurrent_requests_cannot_exceed_the_token_budget_even_on_first_use(client):
    team = await make_team_id()
    manager = BudgetManager()
    a = ctx(team, tokens=100)
    results = await asyncio.gather(*[manager.reserve(a, 0, 30) for _ in range(20)], return_exceptions=True)
    ok = [r for r in results if not isinstance(r, Exception)]
    refused = [r for r in results if isinstance(r, GatewayError)]
    assert len(ok) == 3 and len(refused) == 17  # 3 x 30 = 90 <= 100; a 4th would be 120
    assert all(e.status_code == 429 and e.extra["budget_kind"] == "tokens" for e in refused)
    assert (await read_counters(team))[1] == 90


async def test_http_burst_on_a_fresh_team_never_overshoots_the_token_budget(client):
    install(client, Slow(delay=0.2), Slow(delay=0.2))
    h = await new_team(client, budget_inr=1000)
    await set_token_budget(200)
    body = {"messages": USER, "max_tokens": 50}
    results = await asyncio.gather(*[chat(client, h, body) for _ in range(15)])
    assert {r.status_code for r in results} <= {200, 429}
    rows = await ledger_rows()
    assert sum(r["total_tokens"] for r in rows) <= 200
    assert any(r.status_code == 429 for r in results)


# ------------------------------------------------ settlement / refund behaviour
async def test_settlement_hands_back_the_unused_part_and_forgets_the_reservation(client):
    h = await new_team(client, budget_inr=10)
    assert (await chat(client, h)).status_code == 200
    rows = await ledger_rows()  # waits for the ledger write
    assert await budget_counters() == (rows[0]["cost_micro_inr"], rows[0]["total_tokens"])
    assert client.app.state.limits.budget._inflight == {}


async def test_a_failed_request_releases_everything_it_reserved(client):
    h = await new_team(client, budget_inr=10)
    install(client, Upstream(status=500), Upstream(status=500))
    resp = await chat(client, h, {"messages": USER})
    assert resp.status_code >= 500
    await drain()
    assert await budget_counters() == (0, 0)
    assert client.app.state.limits.budget._inflight == {}


async def test_a_request_stays_counted_until_its_ledger_row_exists(client, monkeypatch):
    """Between 'counter adjusted' and 'ledger row written' a rebuild must not forget the request."""
    from app.core.config import get_settings
    from app.providers.catalog import build_catalog
    from app.services.budget import RequestBilling

    team = await make_team_id()
    manager = BudgetManager()
    a = ctx(team, inr=100, tokens=10_000)
    gate = asyncio.Event()
    real_write = manager.write_ledger

    async def slow_write(*args, **kwargs):
        await gate.wait()  # the ledger write is "in progress"
        return await real_write(*args, **kwargs)

    monkeypatch.setattr(manager, "write_ledger", slow_write)
    res = await manager.reserve(a, 5000, 50)
    mock = next(m for m in build_catalog(get_settings()) if m.id == "mock/echo")
    billing = RequestBilling(manager, res, a, "req-gate-1", est_prompt_tokens=5)
    billing.add_call(mock, {"prompt_tokens": 3, "completion_tokens": 2})
    await billing.finish()  # counter adjusted; ledger row NOT written yet

    try:
        await redis_client.get_redis_client().delete(*BudgetManager.keys(team))  # counters lost
        await manager.reserve(a, 1000, 10)  # rebuild from a ledger that does not have the first request yet
        inr, tok = await read_counters(team)
        assert inr >= 5000 + 1000 and tok >= 50 + 10  # counted (conservatively, at its reserved size)
    finally:
        gate.set()  # never leave the ledger task blocked: shutdown would wait for it forever
    await drain()
    assert res.token not in manager._inflight.get(team, {})
