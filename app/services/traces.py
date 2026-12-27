"""Request traces: record what happened to every request without slowing the request.

  gateway --XADD--> Redis Stream --consumer group--> worker --batch INSERT--> Postgres

* The request path only builds a small dict and hands it to a background task that does
  the XADD. A trace is metadata (status, latency, tokens, cost, cache result), never
  prompt or reply text. At most `max_inflight` of those tasks exist at once: beyond that a
  trace is dropped and COUNTED (`TraceRecorder.dropped`), so a slow Redis cannot make the
  gateway pile up tasks without bound.
* Redis Streams are the durable queue: entries survive a worker crash, a consumer group
  tracks what each worker acknowledged, and entries a crashed worker read but never
  acknowledged are re-claimed (at startup and then periodically) and processed. The stream
  is capped (approximate MAXLEN) so it cannot grow without bound if the worker is down.
* An entry is acknowledged ONLY when its row is in Postgres or it has been moved to the
  dead-letter stream. Nothing is acknowledged just because an insert failed:
    - the database is unreachable (transient)  -> entry stays pending, worker backs off and
      retries; this never consumes the retry budget, so an outage does not dead-letter traces;
    - the row is rejected (permanent, e.g. bad data) -> retried up to `max_attempts` times,
      then copied to the dead-letter stream `tomato:traces:dead` and acknowledged;
    - the payload is not valid JSON / lacks required fields -> dead-lettered at once, so it
      cannot block valid entries.
  The dead-letter stream is capped too; `TraceWorker.stats()` and GET /health/traces show
  written / retrying / dead-lettered counts and the pending backlog.
* The worker is idempotent (`on conflict do nothing`), so redelivery never duplicates a row.
* If Redis is unavailable when the gateway emits a trace, that trace is dropped and counted:
  observability must never take the product down. That is a deliberate at-most-once choice
  on the producer side only.
"""

import asyncio
import json
import logging
import os
import socket
import time
from dataclasses import dataclass, field

from sqlalchemy import exc as sa_exc
from sqlalchemy import text

from app.core.background import spawn
from app.core.database import get_database_engine
from app.core.redis_client import get_redis_client

logger = logging.getLogger("tomato.traces")

STREAM = "tomato:traces"
GROUP = "tomato-trace-writers"
DEAD_STREAM = "tomato:traces:dead"
DEAD_MAXLEN = 10_000
MAX_INFLIGHT_EMITS = 1000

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

    def __init__(self, enabled: bool = True, maxlen: int = 100_000, max_inflight: int = MAX_INFLIGHT_EMITS) -> None:
        self.enabled = enabled
        self.maxlen = maxlen
        self.max_inflight = max_inflight
        self.dropped = 0  # traces never queued (too many in flight, or Redis refused them)
        self._inflight = 0

    def emit(self, trace: RequestTrace) -> None:
        if not self.enabled or trace.emitted:
            return
        trace.emitted = True
        if self._inflight >= self.max_inflight:
            self.dropped += 1
            if self.dropped % 100 == 1:
                logger.warning("trace dropped: %d emits already in flight (%d dropped so far)", self._inflight, self.dropped)
            return
        self._inflight += 1
        spawn(self._write(trace.to_event()))

    async def _write(self, event: dict) -> None:
        try:
            await get_redis_client().xadd(
                STREAM, {"d": json.dumps(event)}, maxlen=self.maxlen, approximate=True
            )
        except Exception:
            self.dropped += 1
            logger.warning("trace dropped: Redis unavailable", exc_info=True)
        finally:
            self._inflight -= 1


def _is_transient(exc: BaseException) -> bool:
    """True when the failure says 'the database is unreachable', not 'this row is bad'."""
    if isinstance(exc, (OSError, TimeoutError, asyncio.TimeoutError)):  # includes ConnectionError
        return True
    if isinstance(exc, sa_exc.DBAPIError) and exc.connection_invalidated:
        return True
    return isinstance(exc, (sa_exc.OperationalError, sa_exc.InterfaceError, sa_exc.TimeoutError))


class TraceWorker:
    """Consumer side: Redis Stream -> Postgres. See the module docstring for the delivery rules."""

    def __init__(
        self,
        batch_size: int = 200,
        idle_block_ms: int = 1000,
        max_attempts: int = 5,
        reclaim_idle_ms: int = 30_000,
        reclaim_every_s: float = 30.0,
    ) -> None:
        self.batch_size = batch_size
        self.idle_block_ms = idle_block_ms
        self.max_attempts = max_attempts
        self.reclaim_idle_ms = reclaim_idle_ms
        self.reclaim_every_s = reclaim_every_s
        self.consumer = f"{socket.gethostname()}-{os.getpid()}"
        self._task: asyncio.Task | None = None
        self._stopping = False
        self._lock = asyncio.Lock()
        self._attempts: dict[str, int] = {}  # entry id -> failed (non-transient) deliveries
        self.written = 0
        self.failed = 0  # delivery attempts that failed and left the entry pending
        self.dead_lettered = 0
        self.malformed = 0
        self._batch_had_failures = False

    # ------------------------------------------------------------------ setup
    async def _ensure_group(self) -> None:
        try:
            await get_redis_client().xgroup_create(STREAM, GROUP, id="0", mkstream=True)
        except Exception as exc:  # BUSYGROUP: already exists
            if "BUSYGROUP" not in str(exc):
                raise

    # ----------------------------------------------------------------- writing
    async def _insert(self, events: list[dict]) -> list[BaseException | None]:
        """Insert events; return one outcome per event (None = stored). Never raises."""
        rows = [{k: e.get(k) for k in _FIELDS} for e in events]
        try:
            async with get_database_engine().begin() as conn:
                await conn.execute(_INSERT, rows)
            return [None] * len(rows)
        except Exception:
            logger.warning("batch insert failed; retrying row by row", exc_info=True)
        outcomes: list[BaseException | None] = []
        for row in rows:
            if outcomes and outcomes[-1] is not None and _is_transient(outcomes[-1]):
                outcomes.append(outcomes[-1])  # the database is unreachable: do not hammer it row by row
                continue
            try:
                async with get_database_engine().begin() as conn:
                    await conn.execute(_INSERT, row)
                outcomes.append(None)
            except Exception as exc:
                outcomes.append(exc)
        return outcomes

    async def _dead_letter(self, entry_id: str, fields: dict | None, reason: str) -> None:
        """Keep a copy of an entry we give up on (bounded, inspectable), then acknowledge it."""
        redis = get_redis_client()
        payload = (fields or {}).get("d", "")
        await redis.xadd(
            DEAD_STREAM,
            {"entry_id": str(entry_id), "reason": reason[:500], "d": str(payload)[:4000], "ts": str(time.time())},
            maxlen=DEAD_MAXLEN,
            approximate=True,
        )
        await redis.xack(STREAM, GROUP, entry_id)
        self._attempts.pop(entry_id, None)
        self.dead_lettered += 1
        logger.error("trace entry %s dead-lettered: %s", entry_id, reason[:200])

    async def _process(self, entries) -> int:
        """Handle delivered entries. Returns how many were completed (stored or dead-lettered);
        entries whose insert failed stay pending and are NOT acknowledged."""
        done = 0
        valid: list[tuple[str, dict]] = []
        for entry_id, fields in entries:
            try:
                event = json.loads(fields["d"])
                if not isinstance(event, dict) or not event.get("request_id") or not event.get("team_id"):
                    raise ValueError("missing request_id/team_id")
            except Exception as exc:
                self.malformed += 1
                await self._dead_letter(entry_id, fields, f"malformed: {type(exc).__name__}: {exc}")
                done += 1
                continue
            valid.append((entry_id, event))
        if not valid:
            return done

        outcomes = await self._insert([e for _, e in valid])
        ok_ids: list[str] = []
        for (entry_id, event), outcome in zip(valid, outcomes):
            if outcome is None:
                ok_ids.append(entry_id)
                self._attempts.pop(entry_id, None)
            elif _is_transient(outcome):
                self.failed += 1
                self._batch_had_failures = True  # left pending; not counted against the retry budget
                logger.warning("database unavailable; trace %s stays pending", event.get("request_id"))
            else:
                self.failed += 1
                self._batch_had_failures = True
                n = self._attempts[entry_id] = self._attempts.get(entry_id, 0) + 1
                if n >= self.max_attempts:
                    await self._dead_letter(entry_id, {"d": json.dumps(event)}, f"insert failed {n}x: {type(outcome).__name__}: {outcome}")
                    done += 1
                else:
                    logger.warning("trace %s insert failed (attempt %d/%d)", event.get("request_id"), n, self.max_attempts, exc_info=outcome)
        if ok_ids:
            await get_redis_client().xack(STREAM, GROUP, *ok_ids)
            self.written += len(ok_ids)
            done += len(ok_ids)
        return done

    # ----------------------------------------------------------------- reading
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
        """Our own unacknowledged leftovers (retries) AND new entries, so one failing
        entry can never hold up the entries behind it."""
        redis = get_redis_client()
        async with self._lock:
            pending = await redis.xreadgroup(GROUP, self.consumer, {STREAM: "0"}, count=self.batch_size)
            entries = list(pending[0][1]) if pending else []
            new = await redis.xreadgroup(
                GROUP, self.consumer, {STREAM: ">"}, count=self.batch_size, block=None if entries else block_ms
            )
            if new:
                entries += list(new[0][1])
            return await self._process(entries) if entries else 0

    async def reclaim_abandoned(self, min_idle_ms: int | None = None) -> int:
        """Take over entries a crashed worker read but never acknowledged, and PROCESS them.

        XAUTOCLAIM hands back the claimed entries; they are processed right here (and are
        also ours now, so any that fail are retried like our own). Walks the whole pending
        list, not just the first page. Returns how many were completed."""
        idle = self.reclaim_idle_ms if min_idle_ms is None else min_idle_ms
        redis = get_redis_client()
        total = 0
        try:
            async with self._lock:
                cursor = "0-0"
                for _ in range(1000):  # bounded
                    reply = await redis.xautoclaim(STREAM, GROUP, self.consumer, idle, cursor, count=self.batch_size)
                    cursor, claimed = reply[0], list(reply[1])
                    deleted = list(reply[2]) if len(reply) > 2 else []
                    if deleted:  # trimmed from the stream while pending: nothing left to recover
                        await redis.xack(STREAM, GROUP, *deleted)
                        logger.error("%d pending trace entries were trimmed from the stream before processing", len(deleted))
                    live = [(i, f) for i, f in claimed if f is not None]
                    if len(live) != len(claimed):
                        await redis.xack(STREAM, GROUP, *[i for i, f in claimed if f is None])
                    if live:
                        total += await self._process(live)
                    if str(cursor) in ("0-0", "b'0-0'"):
                        break
        except Exception as exc:
            if "NOGROUP" in str(exc):
                await self._ensure_group()
            else:
                logger.warning("xautoclaim failed", exc_info=True)
        return total

    async def flush(self) -> None:
        """Process everything currently queued (tests and shutdown). Stops as soon as a pass
        completes nothing, so failing entries stay pending instead of spinning here."""
        for _ in range(1000):  # bounded: a stuck stream must not hang shutdown
            if not await self.process_batch(None):
                return

    async def pending_count(self) -> int:
        try:
            return int((await get_redis_client().xpending(STREAM, GROUP))["pending"])
        except Exception:
            return -1  # unknown (no group yet / Redis down)

    async def stats(self) -> dict:
        redis = get_redis_client()
        try:
            dead = int(await redis.xlen(DEAD_STREAM))
        except Exception:
            dead = -1
        return {
            "written": self.written, "failed_attempts": self.failed, "retrying": len(self._attempts),
            "dead_lettered": self.dead_lettered, "malformed": self.malformed,
            "pending": await self.pending_count(), "dead_letter_stream_length": dead,
        }

    # --------------------------------------------------------------- lifecycle
    async def _run(self) -> None:
        backoff = 0.5
        last_reclaim = 0.0
        while not self._stopping:
            try:
                await self._ensure_group()
                if time.monotonic() - last_reclaim >= self.reclaim_every_s:
                    last_reclaim = time.monotonic()
                    await self.reclaim_abandoned()
                self._batch_had_failures = False
                await self.process_batch(self.idle_block_ms)
                if self._batch_had_failures:  # database trouble or a bad row: do not spin on it
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 5.0)
                else:
                    backoff = 0.5
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("trace worker error; backing off", exc_info=True)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 5.0)

    def start(self) -> None:
        if self._task is None:
            self._stopping = False
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        """Stop the loop, then make one bounded last pass. Entries that still cannot be written
        stay in Redis (pending) for the next start to reclaim; they are not discarded."""
        self._stopping = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        try:
            await self._ensure_group()
            await self.reclaim_abandoned(min_idle_ms=0)  # entries a previous consumer name still holds
            await self.flush()
            left = await self.pending_count()
            if left > 0:
                logger.warning("%d trace entries remain pending in Redis; the next start will retry them", left)
        except Exception:
            logger.warning("final trace flush failed; unwritten traces stay in Redis", exc_info=True)
