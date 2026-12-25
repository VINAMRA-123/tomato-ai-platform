"""API-key generation and lookup.

Keys look like  tmt_<43 url-safe chars>  and are stored only as SHA-256 hashes, so a
database leak does not leak usable keys. (A fast hash is fine here: keys are 256-bit
random values, not human passwords, so there is nothing to brute-force.)

Lookups hit a Redis cache first (TTL settings.auth_cache_ttl_seconds) so the hot
path usually avoids Postgres. Revoking a key therefore takes up to that TTL to take
effect everywhere.
"""

import hashlib
import json
import secrets
from dataclasses import asdict, dataclass

from sqlalchemy import text

from app.core.config import get_settings
from app.core.database import get_database_engine
from app.core.redis_client import get_redis_client

KEY_PREFIX = "tmt_"


@dataclass(frozen=True)
class AuthContext:
    team_id: str
    team_name: str
    key_id: str
    rpm: int
    routing_policy: str
    blocked_topics: list[str]
    budget_inr: float | None
    budget_tokens: int | None
    cache_enabled: bool = True
    cache_threshold: float = 0.95
    cache_ttl_s: int = 3600


def generate_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


_LOOKUP_SQL = text(
    """
    select k.id::text as key_id, k.rpm, t.id::text as team_id, t.name as team_name,
           p.routing_policy, p.blocked_topics, p.budget_inr, p.budget_tokens,
           p.cache_enabled, p.cache_threshold, p.cache_ttl_s
    from api_keys k
    join teams t on t.id = k.team_id
    join team_policies p on p.team_id = t.id
    where k.key_hash = :h and k.active
    """
)


async def lookup_api_key(raw_key: str) -> AuthContext | None:
    """Return the key's context, or None if unknown/revoked. Raises on infra failure."""
    key_hash = hash_api_key(raw_key)
    cache_key = f"auth:{key_hash}"

    try:
        cached = await get_redis_client().get(cache_key)
        if cached:
            return AuthContext(**json.loads(cached))
    except Exception:
        pass  # Redis being down must not take authentication down with it.

    async with get_database_engine().connect() as conn:
        row = (await conn.execute(_LOOKUP_SQL, {"h": key_hash})).mappings().first()
    if row is None:
        return None

    ctx = AuthContext(
        team_id=row["team_id"],
        team_name=row["team_name"],
        key_id=row["key_id"],
        rpm=row["rpm"],
        routing_policy=row["routing_policy"],
        blocked_topics=list(row["blocked_topics"] or []),
        budget_inr=float(row["budget_inr"]) if row["budget_inr"] is not None else None,
        budget_tokens=int(row["budget_tokens"]) if row["budget_tokens"] is not None else None,
        cache_enabled=bool(row["cache_enabled"]),
        cache_threshold=round(float(row["cache_threshold"]), 4),
        cache_ttl_s=int(row["cache_ttl_s"]),
    )
    try:
        await get_redis_client().set(
            cache_key, json.dumps(asdict(ctx)), ex=get_settings().auth_cache_ttl_seconds
        )
    except Exception:
        pass
    return ctx
