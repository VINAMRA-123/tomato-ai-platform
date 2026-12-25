"""Measured latency per model (exponentially weighted moving average) for the
`fastest` routing policy.

The metric is "time until the caller has something": total time for non-streaming
requests, time-to-first-chunk for streaming ones. The EWMA update is a Lua script
so concurrent updates cannot lose each other.
"""

import logging

from app.core.redis_client import get_redis_client

logger = logging.getLogger("tomato.latency")

KEY = "tomato:latency_ewma_ms"
ALPHA = 0.3

_UPDATE = """
local old = tonumber(redis.call('HGET', KEYS[1], ARGV[1]))
local x = tonumber(ARGV[2])
if old then x = old * (1 - tonumber(ARGV[3])) + x * tonumber(ARGV[3]) end
redis.call('HSET', KEYS[1], ARGV[1], x)
return tostring(x)
"""


class LatencyTracker:
    async def record(self, model_id: str, millis: float) -> None:
        try:
            script = get_redis_client().register_script(_UPDATE)
            await script(keys=[KEY], args=[model_id, f"{millis:.3f}", ALPHA])
        except Exception:
            logger.warning("could not record latency", exc_info=True)

    async def get_all(self) -> dict[str, float]:
        try:
            raw = await get_redis_client().hgetall(KEY)
            return {model: float(value) for model, value in raw.items()}
        except Exception:
            return {}  # routing falls back to the static latency hints
