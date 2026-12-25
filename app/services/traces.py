"""Request traces: record what happened to every request without slowing the request.

  gateway --XADD--> Redis Stream --consumer group--> worker --batch INSERT--> Postgres

* The request path only builds a small dict and hands it to a background task that does
  the XADD. A trace is metadata (status, latency, tokens, cost, cache result), never
  prompt or reply text.
* Redis Streams give a durable-enough queue: entries survive a worker crash, a consumer
  group tracks what each worker has acknowledged, and unacknowledged entries are
  re-claimed on restart. The stream is capped (approximate MAXLEN) so it cannot grow
  without bound if the worker is down.
* The worker writes in batches (one round trip for up to `batch_size` rows), is
  idempotent (`on conflict do nothing`), and falls back to row-by-row if a batch fails,
  so one bad row cannot block the rest. Failed rows are acknowledged and logged, not
  retried forever.
* If Redis is unavailable the trace is dropped with a warning: observability must never
  take the product down. That is a deliberate at-most-once choice on the producer side.
"""

import asyncio
import json
import logging
import os
import socket
import time
from dataclasses import dataclass, field

from sqlalchemy import text

from app.core.background import spawn
from app.core.database import get_database_engine
from app.core.redis_client import get_redis_client

logger = logging.getLogger("tomato.traces")

STREAM = "tomato:traces"
GROUP = "tomato-trace-writers"

_INSERT = text(
    "insert into traces (request_id, ts, team_id, key_id, status, error_code, provider, model, stream, "
    "latency_ms, ttfb_ms, overhead_ms, prompt_tokens, completion_tokens, cost_micro_inr, cache, attempts, "
    "schema_repair, pii_redacted) values (:request_id, to_timestamp(:ts), cast(:team_id as uuid), "
    "cast(:key_id as uuid), :status, :error_code, :provider, :model, :stream, :latency_ms, :ttfb_ms, "
    ":overhead_ms, :prompt_tokens, :completion_tokens, :cost_micro_inr, :cache, :attempts, "
    ":schema_repair, :pii_redacted) on conflict (request_id) do nothing"
)
_FIELDS = (
    "request_id ts team_id key_id status error_code provider model stream latency_ms ttfb_ms "
    "overhead_ms prompt_tokens completion_tokens cost_micro_inr cache attempts schema_repair pii_redacted"
).split()


@dataclass
class RequestTrace:
    """Filled in by the chat route as the request progresses."""

    request_id: str
    team_id: str
    key_id: str
    stream: bool = False
    started: float = field(default_factory=time.perf_counter)
    wall_ts: float = field(default_factory=time.time)
    status: int = 200
    error_code: str | None = None
    provider: str | None = None
    model: str | None = None
    ttfb_ms: float | None = None
    overhead_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_micro_inr: int = 0
    cache: str = "off"
    attempts: int = 0
    schema_repair: bool = False
    pii_redacted: int = 0
    emitted: bool = False

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    def to_event(self) -> dict:
        latency = self.elapsed_ms()
        return {
            "request_id": self.request_id, "ts": self.wall_ts, "team_id": self.team_id,
            "key_id": self.key_id, "status": self.status, "error_code": self.error_code,
            "provider": self.provider, "model": self.model, "stream": self.stream,
            "latency_ms": round(latency),
            "ttfb_ms": None if self.ttfb_ms is None else round(self.ttfb_ms),
            "overhead_ms": None if self.overhead_ms is None else round(self.overhead_ms, 2),
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "cost_micro_inr": self.cost_micro_inr, "cache": self.cache, "attempts": self.attempts,
            "schema_repair": self.schema_repair, "pii_redacted": self.pii_redacted,
        }


class TraceRecorder:
    """Producer side. `emit` returns immediately; the XADD happens in a background task."""

    def __init__(self, enabled: bool = True, maxlen: int = 100_000) -> None:
        self.enabled = enabled
        self.maxlen = maxlen

    def emit(self, trace: RequestTrace) -> None:
        if not self.enabled or trace.emitted:
            return
        trace.emitted = True
        spawn(self._write(trace.to_event()))

    async def _write(self, event: dict) -> None:
        try:
            await get_redis_client().xadd(
                STREAM, {"d": json.dumps(event)}, maxlen=self.maxlen, approximate=True
            )
        except Exception:
            logger.warning("trace dropped: Redis unavailable", exc_info=True)


class TraceWorker:
    """Consumer side: Redis Stream -> Postgres."""

    def __init__(self, batch_size: int = 200, idle_block_ms: int = 1000) -> None:
        self.batch_size = batch_size
        self.idle_block_ms = idle_block_ms
        self.consumer = f"{socket.gethostname()}-{os.getpid()}"
        self._task: asyncio.Task | None = None
        self._stopping = False
        self._lock = asyncio.Lock()
        self.written = 0
        self.failed = 0

    async def _ensure_group(self) -> None:
        try:
            await get_redis_client().xgroup_create(STREAM, GROUP, id="0", mkstream=True)
        except Exception as exc:  # BUSYGROUP: already exists
            if "BUSYGROUP" not in str(exc):
                raise

    async def _insert(self, events: list[dict]) -> int:
        rows = [{k: e.get(k) for k in _FIELDS} for e in events]
        try:
            async with get_database_engine().begin() as conn:
                await conn.execute(_INSERT, rows)
            return len(rows)
        except Exception:
            logger.warning("batch insert failed; retrying row by row", exc_info=True)
        ok = 0
        for row in rows:
            try:
                async with get_database_engine().begin() as conn:
                    await conn.execute(_INSERT, row)
                ok += 1
            except Exception:
                self.failed += 1
                logger.error("dropping unwritable trace %s", row.get("request_id"), exc_info=True)
        return ok

    async def _process(self, entries) -> int:
        events, ids = [], []
        for entry_id, fields in entries:
            ids.append(entry_id)
            try:
                events.append(json.loads(fields["d"]))
            except Exception:
                self.failed += 1
                logger.error("dropping malformed trace entry %s", entry_id)
        if events:
            self.written += await self._insert(events)
        await get_redis_client().xack(STREAM, GROUP, *ids)
        return len(ids)

    async def process_batch(self, block_ms: int | None) -> int:
        """Handle one batch. Recreates the consumer group if Redis lost it (restart/flush)."""
        try:
            return await self._process_batch(block_ms)
        except Exception as exc:
            if "NOGROUP" not in str(exc) and "UNBLOCKED" not in str(exc):
                raise  # NOGROUP/UNBLOCKED: the stream or group vanished (Redis restart/flush)
            await self._ensure_group()
            return await self._process_batch(block_ms)

    async def _process_batch(self, block_ms: int | None) -> int:
        """First our own unacknowledged leftovers, then new entries."""
        redis = get_redis_client()
        async with self._lock:
            pending = await redis.xreadgroup(GROUP, self.consumer, {STREAM: "0"}, count=self.batch_size)
            entries = pending[0][1] if pending else []
            if not entries:
                new = await redis.xreadgroup(
                    GROUP, self.consumer, {STREAM: ">"}, count=self.batch_size, block=block_ms
                )
                entries = new[0][1] if new else []
            return await self._process(entries) if entries else 0

    async def reclaim_abandoned(self, min_idle_ms: int = 30_000) -> None:
        """Take over entries a crashed worker read but never acknowledged."""
        try:
            await get_redis_client().xautoclaim(STREAM, GROUP, self.consumer, min_idle_ms, "0-0", count=1000)
        except Exception:
            logger.warning("xautoclaim failed", exc_info=True)

    async def flush(self) -> None:
        """Process everything currently queued (used by tests and on shutdown)."""
        for _ in range(1000):  # bounded: a stuck stream must not hang shutdown
            if not await self.process_batch(None):
                return

    async def _run(self) -> None:
        try:
            await self._ensure_group()
            await self.reclaim_abandoned()
        except Exception:
            logger.warning("trace worker could not start; retrying", exc_info=True)
        while not self._stopping:
            try:
                await self._ensure_group()
                await self.process_batch(self.idle_block_ms)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("trace worker error; backing off", exc_info=True)
                await asyncio.sleep(1)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        self._stopping = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        try:
            await self._ensure_group()
            await self.flush()
        except Exception:
            logger.warning("final trace flush failed", exc_info=True)
