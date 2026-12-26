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
    loop = asyncio.get_running_loop()
    while True:
        for t in list(_tasks):
            # Finished tasks are normally removed by their done-callback. If that callback
            # never ran (its loop was closed first), the task would stay forever and make
            # this wait spin; tasks of another closed loop can never finish. Drop both.
            if t.done() or (t.get_loop() is not loop and t.get_loop().is_closed()):
                _tasks.discard(t)
        pending = [t for t in _tasks if t.get_loop() is loop]
        if not pending:
            return
        await asyncio.gather(*pending, return_exceptions=True)
