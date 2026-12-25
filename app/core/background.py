"""Fire-and-forget tasks for work that must stay off the request's critical path
(latency bookkeeping, breaker updates after a stream, later: traces)."""

import asyncio
import logging

logger = logging.getLogger("tomato.background")
_tasks: set[asyncio.Task] = set()


async def _guard(coro):
    try:
        await coro
    except Exception:  # background work must never raise into the event loop
        logger.exception("background task failed")


def spawn(coro) -> None:
    task = asyncio.get_running_loop().create_task(_guard(coro))
    _tasks.add(task)  # keep a strong reference until it finishes
    task.add_done_callback(_tasks.discard)


async def drain() -> None:
    """Wait for pending background tasks (used by tests and graceful shutdown).

    Tasks may spawn further tasks (stream settlement spawns the ledger write), so keep
    waiting until none are left instead of waiting on a single snapshot."""
    while _tasks:
        await asyncio.gather(*list(_tasks), return_exceptions=True)
