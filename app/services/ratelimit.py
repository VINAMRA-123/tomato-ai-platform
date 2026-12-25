"""Per-API-key requests-per-minute limit: a sliding window kept in a Redis sorted set.

Why a sliding window and not a fixed "this minute" counter: a fixed counter lets a
client send `rpm` requests at 12:00:59 and `rpm` more at 12:01:00, i.e. 2x the limit
in two seconds. The window here always looks at the previous 60 seconds.

The check-and-add runs as one Lua script, so concurrent requests cannot both squeeze
through the last slot (10 simultaneous requests against rpm=5 admit exactly 5). Time
comes from the Redis server clock, so several gateway instances agree.
If Redis is unreachable the limiter fails OPEN: losing the limiter must not take the
gateway down (the budget and provider limits still protect the money).
"""

import logging
import math
import uuid
from dataclasses import dataclass

from app.core.errors import GatewayError
from app.core.redis_client import get_redis_client

logger = logging.getLogger("tomato.ratelimit")

# KEYS[1]=zset. ARGV: 1 window ms, 2 limit, 3 unique member.
# Returns {allowed(1|0), remaining | retry_after_ms}
_SCRIPT = """
local t = redis.call('TIME'); local now = t[1] * 1000 + math.floor(t[2] / 1000)
local window = tonumber(ARGV[1]); local limit = tonumber(ARGV[2])
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, now - window)
local count = redis.call('ZCARD', KEYS[1])
if count >= limit then
  local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
  return {0, tonumber(oldest[2]) + window - now}
end
redis.call('ZADD', KEYS[1], now, ARGV[3])
redis.call('PEXPIRE', KEYS[1], window)
return {1, limit - count - 1}
"""


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    remaining: int | None = None
    retry_after_ms: int = 0


class RateLimiter:
    def __init__(self, window_s: float = 60.0) -> None:
        self.window_ms = int(window_s * 1000)
        self._script = None
        self._script_client = None

    def _get_script(self):
        client = get_redis_client()
        if self._script is None or self._script_client is not client:
            self._script = client.register_script(_SCRIPT)
            self._script_client = client
        return self._script

    async def hit(self, key_id: str, limit: int) -> RateDecision:
        try:
            allowed, value = await self._get_script()(
                keys=[f"tomato:rpm:{key_id}"], args=[self.window_ms, limit, uuid.uuid4().hex]
            )
        except Exception:
            logger.warning("rate limiter unavailable; failing open", exc_info=True)
            return RateDecision(True)
        if allowed:
            return RateDecision(True, remaining=int(value))
        return RateDecision(False, retry_after_ms=max(int(value), 1))

    async def check(self, key_id: str, limit: int) -> RateDecision:
        """Count this request; raise the 429 if the key is over its limit."""
        decision = await self.hit(key_id, limit)
        if not decision.allowed:
            seconds = max(1, math.ceil(decision.retry_after_ms / 1000))
            raise GatewayError(
                429,
                "rate_limit_exceeded",
                f"Rate limit of {limit} requests per minute reached. Retry in {seconds}s.",
                "rate_limit_error",
                headers={"Retry-After": str(seconds)},
            )
        return decision
