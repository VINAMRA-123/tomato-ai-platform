"""Per-provider circuit breaker with its state in Redis.

States
  closed     normal. Failures are recorded in a rolling window (sorted set).
  open       `threshold` failures inside `window` opened it. Calls are refused until
             `open_until` (the cooldown) has passed.
  half_open  the cooldown is over: exactly ONE request is let through as a probe.
             Probe succeeds -> closed (cooldown reset). Probe fails -> open again with
             the cooldown doubled (capped at max_cooldown).

Every transition runs inside a Lua script, so concurrent gateway workers cannot
race (e.g. two requests can never both become the probe). All timestamps come from
the Redis server clock, so gateway instances never disagree about time.
If Redis is unreachable the breaker fails OPEN-for-traffic (it allows the call):
losing the breaker must not take the gateway down with it.
"""

import logging
import uuid
from dataclasses import dataclass

from app.core.redis_client import get_redis_client

logger = logging.getLogger("tomato.breaker")

_NOW = "local t = redis.call('TIME'); local now = t[1] * 1000 + math.floor(t[2] / 1000)\n"

# KEYS[1]=state hash. ARGV[1]=probe ttl ms. Returns allow | probe | deny
_ALLOW = _NOW + """
local state = redis.call('HGET', KEYS[1], 'state')
if not state or state == 'closed' then return 'allow' end
if state == 'open' then
  local open_until = tonumber(redis.call('HGET', KEYS[1], 'open_until') or '0')
  if now < open_until then return 'deny' end
  redis.call('HSET', KEYS[1], 'state', 'half_open', 'probe_until', now + tonumber(ARGV[1]))
  return 'probe'
end
local probe_until = tonumber(redis.call('HGET', KEYS[1], 'probe_until') or '0')
if now < probe_until then return 'deny' end
redis.call('HSET', KEYS[1], 'probe_until', now + tonumber(ARGV[1]))
return 'probe'
"""

# KEYS[1]=state hash, KEYS[2]=failure zset.
# ARGV: 1 is_probe, 2 threshold, 3 window ms, 4 base cooldown ms, 5 max cooldown ms, 6 member
_FAILURE = _NOW + """
local state = redis.call('HGET', KEYS[1], 'state') or 'closed'
if state == 'half_open' then
  if ARGV[1] == '1' then
    local cd = tonumber(redis.call('HGET', KEYS[1], 'cooldown') or ARGV[4])
    cd = math.min(cd * 2, tonumber(ARGV[5]))
    redis.call('HSET', KEYS[1], 'state', 'open', 'open_until', now + cd, 'cooldown', cd)
    return 'reopened'
  end
  return 'ignored'
end
if state == 'open' then return 'ignored' end
redis.call('ZADD', KEYS[2], now, ARGV[6])
redis.call('ZREMRANGEBYSCORE', KEYS[2], 0, now - tonumber(ARGV[3]))
redis.call('PEXPIRE', KEYS[2], tonumber(ARGV[3]) * 2)
if redis.call('ZCARD', KEYS[2]) >= tonumber(ARGV[2]) then
  redis.call('HSET', KEYS[1], 'state', 'open', 'open_until', now + tonumber(ARGV[4]),
             'cooldown', tonumber(ARGV[4]))
  redis.call('DEL', KEYS[2])
  return 'opened'
end
return 'counted'
"""

# KEYS[1]=state hash, KEYS[2]=failure zset. ARGV: 1 is_probe, 2 base cooldown ms
_SUCCESS = """
if ARGV[1] == '1' and redis.call('HGET', KEYS[1], 'state') == 'half_open' then
  redis.call('HSET', KEYS[1], 'state', 'closed', 'cooldown', tonumber(ARGV[2]))
  redis.call('DEL', KEYS[2])
  return 'closed'
end
return 'noop'
"""


@dataclass(frozen=True)
class BreakerConfig:
    failure_threshold: int = 5
    window_s: float = 30.0
    cooldown_s: float = 20.0
    max_cooldown_s: float = 120.0
    probe_ttl_s: float = 60.0


def _ms(seconds: float) -> int:
    return int(seconds * 1000)


class CircuitBreaker:
    def __init__(self, config: BreakerConfig):
        self.config = config

    @staticmethod
    def _keys(provider: str) -> tuple[str, str]:
        return f"tomato:cb:{provider}", f"tomato:cb:{provider}:fails"

    async def _run(self, source: str, keys: list[str], args: list, default: str) -> str:
        try:
            script = get_redis_client().register_script(source)
            return await script(keys=keys, args=args)
        except Exception:
            logger.warning("circuit breaker unavailable; failing open", exc_info=True)
            return default

    async def allow(self, provider: str) -> str:
        """'allow' (closed), 'probe' (you are the single half-open probe) or 'deny'."""
        state_key, _ = self._keys(provider)
        return await self._run(_ALLOW, [state_key], [_ms(self.config.probe_ttl_s)], "allow")

    async def record_failure(self, provider: str, is_probe: bool = False) -> str:
        state_key, fails_key = self._keys(provider)
        c = self.config
        return await self._run(
            _FAILURE,
            [state_key, fails_key],
            [
                int(is_probe), c.failure_threshold, _ms(c.window_s), _ms(c.cooldown_s),
                _ms(c.max_cooldown_s), uuid.uuid4().hex,
            ],
            "error",
        )

    async def record_success(self, provider: str, is_probe: bool = False) -> str:
        state_key, fails_key = self._keys(provider)
        return await self._run(
            _SUCCESS, [state_key, fails_key], [int(is_probe), _ms(self.config.cooldown_s)], "error"
        )

    async def snapshot(self, provider: str) -> dict:
        """Current state for dashboards, /health/breakers and tests."""
        state_key, _ = self._keys(provider)
        try:
            data = await get_redis_client().hgetall(state_key)
        except Exception:
            return {"state": "unknown"}
        state = data.get("state", "closed")
        return {
            "state": state,
            # The deadline only means something while the breaker is not closed.
            "open_until_ms": int(data["open_until"]) if state != "closed" and "open_until" in data else None,
            "cooldown_ms": int(data["cooldown"]) if "cooldown" in data else None,
        }
