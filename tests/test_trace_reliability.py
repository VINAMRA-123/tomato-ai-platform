"""Trace delivery guarantees: nothing is acknowledged unless it is stored or dead-lettered."""

import asyncio
import json
import uuid

import pytest
from sqlalchemy import exc as sa_exc
from sqlalchemy import text

from app.core import redis_client
from app.core.background import drain
from app.core.database import get_database_engine
from app.services import traces as traces_mod
from app.services.traces import DEAD_STREAM, GROUP, STREAM, RequestTrace, TraceRecorder, TraceWorker
from tests.helpers import trace_rows


@pytest.fixture
async def worker(client):
    """A fresh worker we drive by hand; the app's own background worker is stopped first."""
    await client.app.state.trace_worker.stop()
    w = TraceWorker(batch_size=50, idle_block_ms=10, max_attempts=3, reclaim_idle_ms=0)
    await w._ensure_group()
    return w


@pytest.fixture
async def team_id(client):
    async with get_database_engine().begin() as conn:
        return str((await conn.execute(text("insert into teams (name) values (gen_random_uuid()::text) returning id"))).scalar_one())


def event(team: str, **over) -> dict:
    base = {
        "request_id": f"req_{uuid.uuid4().hex[:12]}", "ts": 1_800_000_000.0, "team_id": team, "key_id": None,
        "status": 200, "error_code": None, "provider": "mock", "model": "mock/echo", "stream": False,
        "latency_ms": 5, "ttfb_ms": None, "overhead_ms": 1.0, "prompt_tokens": 1, "completion_tokens": 1,
        "cost_micro_inr": 10, "cache": "off", "attempts": 1, "schema_repair": False, "pii_redacted": 0,
    }
    return {**base, **over}


async def add(ev: dict | str) -> str:
    payload = ev if isinstance(ev, str) else json.dumps(ev)
    return await redis_client.get_redis_client().xadd(STREAM, {"d": payload})


async def count_rows() -> int:
    async with get_database_engine().connect() as conn:
        return (await conn.execute(text("select count(*) from traces"))).scalar_one()


async def pending() -> int:
    return int((await redis_client.get_redis_client().xpending(STREAM, GROUP))["pending"])


async def dead() -> list:
    return await redis_client.get_redis_client().xrange(DEAD_STREAM)


class Flaky:
    """Stands in for the DB engine: while `mode` is set, every transaction fails that way."""

    def __init__(self, real, mode=None):
        self.real, self.mode, self.calls = real, mode, 0

    def begin(self):
        self.calls += 1
        if self.mode == "down":
            raise ConnectionRefusedError("postgres is down")
        if self.mode == "bad_data":
            raise sa_exc.DataError("insert", {}, Exception("rejected row"))
        return self.real.begin()


# ----------------------------------------------------------- crash recovery
async def test_reclaim_processes_entries_a_crashed_worker_never_acknowledged(client, worker, team_id):
    ids = [await add(event(team_id)) for _ in range(3)]
    r = redis_client.get_redis_client()
    got = await r.xreadgroup(GROUP, "crashed-worker", {STREAM: ">"}, count=10)  # read, then died
    assert len(got[0][1]) == 3 and await pending() == 3 and await count_rows() == 0
    done = await worker.reclaim_abandoned(min_idle_ms=0)  # NOT followed by flush(): reclaim itself must process
    assert done == 3 and await count_rows() == 3 and await pending() == 0 and ids


async def test_reclaim_walks_more_than_one_page_of_abandoned_entries(client, worker, team_id):
    worker.batch_size = 10
    for _ in range(25):
        await add(event(team_id))
    await redis_client.get_redis_client().xreadgroup(GROUP, "crashed-worker", {STREAM: ">"}, count=100)
    assert await worker.reclaim_abandoned(min_idle_ms=0) == 25
    assert await count_rows() == 25 and await pending() == 0


# ---------------------------------------------------------- database trouble
async def test_database_down_keeps_entries_pending_and_loses_nothing(client, worker, team_id, monkeypatch):
    real = get_database_engine()
    flaky = Flaky(real, "down")
    monkeypatch.setattr(traces_mod, "get_database_engine", lambda: flaky)
    for _ in range(4):
        await add(event(team_id))
    for _ in range(6):  # far more passes than max_attempts: an OUTAGE must not burn the retry budget
        await worker.flush()
    assert await count_rows() == 0
    assert await pending() == 4  # still in Redis, not acknowledged
    assert worker.dead_lettered == 0 and await dead() == [] and worker.written == 0 and worker.failed >= 4
    flaky.mode = None  # database is back
    await worker.flush()
    assert await count_rows() == 4 and await pending() == 0 and worker.written == 4


async def test_retry_succeeds_after_a_temporary_row_failure(client, worker, team_id, monkeypatch):
    flaky = Flaky(get_database_engine(), "bad_data")
    monkeypatch.setattr(traces_mod, "get_database_engine", lambda: flaky)
    await add(event(team_id))
    await worker.flush()  # attempt 1 fails
    await worker.flush()  # attempt 2 fails
    assert await count_rows() == 0 and await pending() == 1 and worker.dead_lettered == 0
    flaky.mode = None
    await worker.flush()  # attempt 3 succeeds (max_attempts is 3, so it was the last chance)
    assert await count_rows() == 1 and await pending() == 0
    assert worker.dead_lettered == 0 and await dead() == [] and worker._attempts == {}


async def test_persistent_row_failure_is_dead_lettered_not_silently_dropped(client, worker, team_id, monkeypatch):
    good1, good2 = event(team_id), event(team_id)
    poison = event("not-a-uuid")  # valid JSON, but Postgres will always reject team_id
    await add(good1)
    poison_id = await add(poison)
    await add(good2)
    for _ in range(worker.max_attempts):
        await worker.flush()
    rows = await trace_rows(client)
    assert {r["request_id"] for r in rows} == {good1["request_id"], good2["request_id"]}  # good rows were not blocked
    assert await pending() == 0 and worker.dead_lettered == 1
    (entry,) = await dead()
    assert entry[1]["entry_id"] == poison_id and "insert failed 3x" in entry[1]["reason"]
    assert poison["request_id"] in entry[1]["d"]  # the payload is kept for inspection / replay
    assert (await worker.stats())["dead_letter_stream_length"] == 1


async def test_a_failing_pending_entry_does_not_hold_up_newer_entries(client, worker, team_id):
    await add(event("not-a-uuid"))  # poison
    await worker.process_batch(None)  # one pass = attempt 1: it stays pending
    assert await pending() == 1
    later = event(team_id)
    await add(later)  # arrives while the poison entry is still being retried
    await worker.process_batch(None)  # one pass: retries the poison entry AND stores the new one
    assert [r["request_id"] for r in await trace_rows(client)] == [later["request_id"]]
    assert await pending() == 1  # only the poison one is still waiting


# ------------------------------------------------------------------ malformed
async def test_malformed_entries_are_dead_lettered_and_never_block_valid_ones(client, worker, team_id):
    r = redis_client.get_redis_client()
    await add("{not json")
    await add(json.dumps([1, 2, 3]))  # JSON, but not an object
    await add(json.dumps({"hello": "world"}))  # object without request_id/team_id
    await r.xadd(STREAM, {"other": "field"})  # no payload field at all
    good = event(team_id)
    await add(good)
    await worker.flush()
    assert [x["request_id"] for x in await trace_rows(client)] == [good["request_id"]]
    assert await pending() == 0 and worker.malformed == 4 and worker.dead_lettered == 4
    assert len(await dead()) == 4 and all(e[1]["reason"].startswith("malformed") for e in await dead())


# --------------------------------------------------------- stream / group loss
async def test_worker_recreates_a_destroyed_consumer_group(client, worker, team_id):
    await redis_client.get_redis_client().xgroup_destroy(STREAM, GROUP)
    await add(event(team_id))
    await worker.flush()  # NOGROUP -> recreate -> continue
    assert await count_rows() == 1 and await pending() == 0
    assert await worker.reclaim_abandoned(min_idle_ms=0) == 0  # and reclaim copes with it too


async def test_worker_recovers_when_the_whole_stream_is_flushed(client, worker, team_id):
    await add(event(team_id))
    await worker.flush()
    await redis_client.get_redis_client().flushdb()  # stream and group are gone
    ev = event(team_id)
    await add(ev)
    await worker.flush()
    assert {r["request_id"] for r in await trace_rows(client)} >= {ev["request_id"]} and await count_rows() == 2


# ------------------------------------------------------------------- shutdown
async def test_graceful_shutdown_flushes_what_is_queued(client, team_id):
    worker = client.app.state.trace_worker
    for _ in range(5):
        await add(event(team_id))
    await worker.stop()  # final flush
    assert await count_rows() == 5 and await pending() == 0


async def test_shutdown_with_the_database_down_leaves_entries_for_the_next_start(client, team_id, monkeypatch):
    worker = client.app.state.trace_worker
    flaky = Flaky(get_database_engine(), "down")
    monkeypatch.setattr(traces_mod, "get_database_engine", lambda: flaky)
    for _ in range(3):
        await add(event(team_id))
    await worker.stop()  # must return (bounded) and must not discard anything
    assert await count_rows() == 0 and await pending() == 3
    flaky.mode = None
    restarted = TraceWorker(reclaim_idle_ms=0)  # "next start"
    await restarted.stop()
    assert await count_rows() == 3 and await pending() == 0


async def test_worker_backs_off_instead_of_spinning_while_the_database_is_down(client, team_id, monkeypatch):
    worker = client.app.state.trace_worker  # the app's own running worker
    flaky = Flaky(get_database_engine(), "down")
    monkeypatch.setattr(traces_mod, "get_database_engine", lambda: flaky)
    await add(event(team_id))
    await asyncio.sleep(1.8)
    assert 1 <= flaky.calls <= 8  # backoff 0.5s, 1s, ... not hundreds of retries
    flaky.mode = None
    for _ in range(100):
        if await count_rows() == 1:
            break
        await asyncio.sleep(0.1)
    assert await count_rows() == 1


# ----------------------------------------------------------- producer is bounded
async def test_emitting_traces_never_creates_unbounded_tasks(client, monkeypatch):
    gate = asyncio.Event()

    class SlowRedis:
        added = 0

        async def xadd(self, *a, **k):
            await gate.wait()
            SlowRedis.added += 1

    monkeypatch.setattr(traces_mod, "get_redis_client", lambda: SlowRedis())
    rec = TraceRecorder(True, 100, max_inflight=3)
    before = len(__import__("app.core.background", fromlist=["_tasks"])._tasks)
    try:
        for i in range(50):
            rec.emit(RequestTrace(f"r{i}", "t", "k"))
        after = len(__import__("app.core.background", fromlist=["_tasks"])._tasks)
        assert after - before == 3 and rec.dropped == 47  # bounded, and the drops are counted
    finally:
        gate.set()  # never leave tasks blocked: shutdown would wait for them forever
    await drain()
    assert SlowRedis.added == 3 and rec._inflight == 0


async def test_a_trace_is_only_emitted_once_and_redis_errors_are_counted(client, monkeypatch):
    class DeadRedis:
        async def xadd(self, *a, **k):
            raise ConnectionError("redis down")

    monkeypatch.setattr(traces_mod, "get_redis_client", lambda: DeadRedis())
    rec = TraceRecorder(True, 100)
    t = RequestTrace("r1", "t", "k")
    rec.emit(t)
    rec.emit(t)  # second emit of the same trace is ignored
    await drain()
    assert rec.dropped == 1 and rec._inflight == 0


# ------------------------------------------------------------------ observable
async def test_health_traces_reports_the_pipeline_state(client, worker, team_id):
    await add("{broken")
    await add(event(team_id))
    await worker.flush()
    body = (await client.get("/health/traces")).json()
    assert body["pending"] == 0 and body["producer_dropped"] == 0
    assert body["dead_letter_stream_length"] >= 1
