"""Team budgets (₹ and tokens): reserve before the call, settle after it.

The problem: a budget check that reads "spent so far" and then lets the request run is
racy. 20 requests arriving together all see ₹0 spent and all proceed, so the team
overshoots by up to 20x one request's cost. And the cost of a request is only known
AFTER the provider answers.

The fix is the same idea as a card pre-authorisation:

  reserve  atomically (one Lua script) check `used + estimate <= limit` and add the
           estimate to the counters. Concurrent requests see each other's reservations.
           Reject with 429 `budget_exceeded` if it does not fit.
  settle   when the provider has answered, replace the estimate by the real cost
           (provider-reported tokens x list price). Cheap replies hand the unused
           reservation back.
  release  the request failed before consuming anything: give the whole estimate back.

The estimate is a worst case (input size + max_tokens, priced at the most expensive
candidate), so budgets are never overshot by in-flight requests. The price: a team
within one worst-case request of its limit can be refused a request that would have
fit. That conservative bias is deliberate.

Money is integer micro-rupees (1 INR = 1,000,000). Because list prices are ₹ per MILLION
tokens, `tokens x price` is already micro-rupees: no floating point drift.

Durable truth is the Postgres `usage_ledger`; Redis counters are a fast cache of it.
If a counter is missing (Redis flushed, TTL expired, first request) it is rebuilt from
the ledger before the check. Requests in flight at that moment are not in the ledger
yet, so a rebuild can briefly under-count them: the one place the guarantee is soft.
If Redis (or the ledger read needed to rebuild a counter) is unavailable, a team that HAS a
limit gets a controlled 503 `budget_unavailable`: letting the request through would spend
money the budget may not cover, and the spend would never be counted. Teams without any limit
are unaffected (they never touch Redis here).

Rebuilding a counter must not forget requests that already hold a reservation. Those are not
in the ledger yet, so each process remembers its own in-flight reservations and adds them to
the rebuilt counter. A reservation is forgotten only AFTER its ledger row is written, so a
rebuild can briefly count one request twice (conservative) but never zero times. This relies on
one gateway process; with several, each process would only know its own reservations.
"""

import asyncio
import logging
import math
import time
import uuid
from dataclasses import dataclass, field

from sqlalchemy import text

from app.core.background import spawn
from app.core.database import get_database_engine
from app.core.errors import GatewayError
from app.core.redis_client import get_redis_client
from app.providers.catalog import ModelInfo
from app.services.auth import AuthContext

logger = logging.getLogger("tomato.budget")

MICRO = 1_000_000
INFLIGHT_MAX_AGE_S = 600.0  # a reservation older than this was abandoned (provider timeouts are far shorter)

# KEYS: 1 inr counter, 2 token counter. ARGV: 1 inr limit (-1 = none), 2 token limit (-1),
# 3 est inr, 4 est tokens, 5 ttl ms.
_RESERVE = """
local inr = redis.call('GET', KEYS[1]); local tok = redis.call('GET', KEYS[2])
if (not inr) or (not tok) then return {'unseeded'} end
inr = tonumber(inr); tok = tonumber(tok)
local lim_inr = tonumber(ARGV[1]); local lim_tok = tonumber(ARGV[2])
local est_inr = tonumber(ARGV[3]); local est_tok = tonumber(ARGV[4])
if lim_inr >= 0 and (inr >= lim_inr or inr + est_inr > lim_inr) then return {'rejected', 'inr', inr} end
if lim_tok >= 0 and (tok >= lim_tok or tok + est_tok > lim_tok) then return {'rejected', 'tokens', tok} end
redis.call('INCRBY', KEYS[1], est_inr); redis.call('INCRBY', KEYS[2], est_tok)
redis.call('PEXPIRE', KEYS[1], ARGV[5]); redis.call('PEXPIRE', KEYS[2], ARGV[5])
return {'ok'}
"""

# Adjust by (actual - reserved). Only touches counters that still exist, never goes below 0.
# KEYS: 1 inr, 2 tokens. ARGV: 1 delta inr, 2 delta tokens, 3 ttl ms.
_ADJUST = """
for i = 1, 2 do
  if redis.call('EXISTS', KEYS[i]) == 1 then
    local v = redis.call('INCRBY', KEYS[i], ARGV[i])
    if v < 0 then redis.call('INCRBY', KEYS[i], -v) end
    redis.call('PEXPIRE', KEYS[i], ARGV[3])
  end
end
return 1
"""


def estimate_tokens(value) -> int:
    """Rough token count: UTF-8 bytes / 4. Bytes (not characters) so Devanagari, which
    costs more tokens per character than English, is not badly under-estimated."""
    import json

    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return math.ceil(len(raw.encode("utf-8")) / 4)


def cost_micro_inr(model: ModelInfo, prompt_tokens: int, completion_tokens: int) -> int:
    return round(
        prompt_tokens * model.price_in_inr_per_mtok + completion_tokens * model.price_out_inr_per_mtok
    )


@dataclass
class Reservation:
    team_id: str
    inr_micro: int = 0
    tokens: int = 0
    tracked: bool = False  # True when counters were actually incremented
    token: str = field(default_factory=lambda: uuid.uuid4().hex)  # identifies it in the in-flight registry


@dataclass
class CallUsage:
    """One provider call made on behalf of a request (a schema repair makes two)."""

    model: ModelInfo
    usage: dict | None
    out_chars: int = 0


class BudgetManager:
    def __init__(self, counter_ttl_s: int = 21600) -> None:
        self.ttl_ms = counter_ttl_s * 1000
        self._scripts: dict[str, object] = {}
        self._client = None
        self._seed_locks: dict[str, asyncio.Lock] = {}
        # team_id -> {reservation token -> (inr_micro, tokens, monotonic start)}
        self._inflight: dict[str, dict[str, tuple[int, int, float]]] = {}

    # ------------------------------------------------------------------ redis
    def _script(self, name: str, source: str):
        client = get_redis_client()
        if self._client is not client:
            self._scripts.clear()
            self._client = client
        if name not in self._scripts:
            self._scripts[name] = client.register_script(source)
        return self._scripts[name]

    @staticmethod
    def keys(team_id: str) -> list[str]:
        return [f"tomato:budget:{team_id}:inr", f"tomato:budget:{team_id}:tokens"]

    def _inflight_totals(self, team_id: str) -> tuple[int, int]:
        cutoff = time.monotonic() - INFLIGHT_MAX_AGE_S
        entries = self._inflight.get(team_id, {})
        for token in [t for t, (_, _, started) in entries.items() if started < cutoff]:
            del entries[token]  # abandoned: never settled (should not happen; bounded just in case)
        return sum(e[0] for e in entries.values()), sum(e[1] for e in entries.values())

    async def _seed(self, team_id: str) -> None:
        """Rebuild the counters = settled ledger spend + this process's in-flight reservations.

        Serialised per team so concurrent first requests seed once; SET NX keeps whichever
        value landed first if another process seeded at the same time. Any failure raises
        (the caller turns it into a 503): a half-seeded counter must never be trusted."""
        lock = self._seed_locks.setdefault(team_id, asyncio.Lock())
        async with lock:
            client = get_redis_client()
            inr_key, tok_key = self.keys(team_id)
            if await client.exists(inr_key, tok_key) == 2:
                return  # a concurrent request seeded while we waited for the lock
            async with get_database_engine().connect() as conn:
                row = (
                    await conn.execute(
                        text(
                            "select coalesce(sum(cost_micro_inr),0), coalesce(sum(total_tokens),0) "
                            "from usage_ledger where team_id = cast(:t as uuid) and status = 'settled'"
                        ),
                        {"t": team_id},
                    )
                ).one()
            held_inr, held_tok = self._inflight_totals(team_id)
            await client.set(inr_key, int(row[0]) + held_inr, nx=True, px=self.ttl_ms)
            await client.set(tok_key, int(row[1]) + held_tok, nx=True, px=self.ttl_ms)

    def forget(self, res: "Reservation") -> None:
        """The reservation is fully settled (ledger row written): stop counting it as in flight."""
        entries = self._inflight.get(res.team_id)
        if entries is not None:
            entries.pop(res.token, None)
            if not entries:
                del self._inflight[res.team_id]

    @staticmethod
    def _unavailable() -> GatewayError:
        return GatewayError(
            503,
            "budget_unavailable",
            "Budget enforcement is temporarily unavailable, so this request was not run. Please retry shortly.",
            "api_error",
            headers={"Retry-After": "5"},
        )

    # -------------------------------------------------------------- operations
    async def reserve(self, auth: AuthContext, est_inr_micro: int, est_tokens: int) -> Reservation:
        if auth.budget_inr is None and auth.budget_tokens is None:
            return Reservation(auth.team_id)  # unlimited team: nothing to reserve
        limit_inr = round(auth.budget_inr * MICRO) if auth.budget_inr is not None else -1
        limit_tok = auth.budget_tokens if auth.budget_tokens is not None else -1
        try:
            for _ in range(3):
                result = await self._script("reserve", _RESERVE)(
                    keys=self.keys(auth.team_id),
                    args=[limit_inr, limit_tok, est_inr_micro, est_tokens, self.ttl_ms],
                )
                if result[0] == "ok":
                    res = Reservation(auth.team_id, est_inr_micro, est_tokens, tracked=True)
                    self._inflight.setdefault(auth.team_id, {})[res.token] = (est_inr_micro, est_tokens, time.monotonic())
                    return res
                if result[0] == "rejected":
                    raise self._exceeded(result[1], limit_inr, limit_tok)
                await self._seed(auth.team_id)
        except GatewayError:
            raise
        except Exception as exc:
            # A team with a limit must never run untracked. Unlimited teams returned above.
            logger.error("budget store unavailable; refusing the request (503)", exc_info=True)
            raise self._unavailable() from exc
        logger.error("could not seed budget counters; refusing the request (503)")
        raise self._unavailable()

    @staticmethod
    def _exceeded(kind: str, limit_inr: int, limit_tok: int) -> GatewayError:
        if kind == "inr":
            message = f"Team budget of ₹{limit_inr / MICRO:g} is exhausted or too low for this request."
        else:
            message = f"Team token budget of {limit_tok} tokens is exhausted or too low for this request."
        return GatewayError(
            429,
            "budget_exceeded",
            message,
            "insufficient_quota",
            extra={"budget_kind": kind},
        )

    async def adjust(self, res: Reservation, actual_inr_micro: int, actual_tokens: int) -> None:
        if not res.tracked:
            return
        try:
            await self._script("adjust", _ADJUST)(
                keys=self.keys(res.team_id),
                args=[actual_inr_micro - res.inr_micro, actual_tokens - res.tokens, self.ttl_ms],
            )
        except Exception:
            logger.warning("budget adjust failed", exc_info=True)

    async def write_ledger(
        self,
        request_id: str,
        auth: AuthContext,
        model: ModelInfo | None,
        prompt: int,
        completion: int,
        cost_micro: int,
        status: str,
        cache_hit: bool = False,
    ) -> None:
        async with get_database_engine().begin() as conn:
            await conn.execute(
                text(
                    "insert into usage_ledger (request_id, team_id, key_id, provider, model, prompt_tokens, "
                    "completion_tokens, total_tokens, cost_micro_inr, status, cache_hit) "
                    "values (:r, cast(:t as uuid), cast(:k as uuid), :p, :m, :pt, :ct, :tt, :c, :s, :h) "
                    "on conflict (request_id) do nothing"
                ),
                {
                    "r": request_id,
                    "t": auth.team_id,
                    "k": auth.key_id,
                    "p": model.provider if model else None,
                    "m": model.id if model else None,
                    "pt": prompt,
                    "ct": completion,
                    "tt": prompt + completion,
                    "c": cost_micro,
                    "s": status,
                    "h": cache_hit,
                },
            )


@dataclass
class RequestBilling:
    """Everything needed to settle one request. Created after a successful reserve."""

    manager: BudgetManager
    reservation: Reservation
    auth: AuthContext
    request_id: str
    est_prompt_tokens: int
    calls: list[CallUsage] = field(default_factory=list)
    finished: bool = False
    waited_ms: float = 0.0  # time spent inside providers, for the overhead metric
    cache_hit_model: ModelInfo | None = None

    def add_call(
        self, model: ModelInfo, usage: dict | None, out_chars: int = 0, waited_ms: float = 0.0
    ) -> None:
        self.calls.append(CallUsage(model, usage, out_chars))
        self.waited_ms += waited_ms

    def mark_cache_hit(self, model: ModelInfo | None) -> None:
        """Served from the semantic cache: no provider call, nothing is spent."""
        self.cache_hit_model = model or False  # type: ignore[assignment]

    def totals(self) -> tuple[int, int, int]:
        """(prompt_tokens, completion_tokens, cost_micro_inr) across all calls."""
        prompt = completion = cost = 0
        for call in self.calls:
            usage = call.usage or {}
            p = usage.get("prompt_tokens")
            c = usage.get("completion_tokens")
            if p is None or c is None:  # provider gave no usage: estimate from what we saw
                p = self.est_prompt_tokens if p is None else p
                c = math.ceil(call.out_chars / 4) if c is None else c
            prompt += int(p)
            completion += int(c)
            cost += cost_micro_inr(call.model, int(p), int(c))
        return prompt, completion, cost

    async def finish(self) -> None:
        """Settle (if any provider call happened) or release. Idempotent, never raises."""
        if self.finished:
            return
        self.finished = True
        try:
            if self.calls:
                prompt, completion, cost = self.totals()
                await self.manager.adjust(self.reservation, cost, prompt + completion)
                status, model = "settled", self.calls[-1].model
            else:
                await self.manager.adjust(self.reservation, 0, 0)
                prompt = completion = cost = 0
                hit = self.cache_hit_model is not None
                status, model = ("settled" if hit else "released"), (self.cache_hit_model or None)
            spawn(self._write_then_forget(model, prompt, completion, cost, status))
        except Exception:
            logger.exception("could not settle request %s", self.request_id)
            self.manager.forget(self.reservation)

    async def _write_then_forget(self, model, prompt: int, completion: int, cost: int, status: str) -> None:
        try:
            await self.manager.write_ledger(
                self.request_id, self.auth, model, prompt, completion, cost, status,
                cache_hit=self.cache_hit_model is not None,
            )
        finally:  # only now is the spend visible to a counter rebuild
            self.manager.forget(self.reservation)

    def finish_in_background(self) -> None:
        """For cancellation paths where awaiting is not safe."""
        if not self.finished:
            spawn(self.finish())
