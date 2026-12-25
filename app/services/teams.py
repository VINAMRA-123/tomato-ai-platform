import uuid

from sqlalchemy import text

from app.core.database import get_database_engine
from app.services.auth import KEY_PREFIX, generate_api_key, hash_api_key


async def create_team_with_key(
    name: str | None = None,
    rpm: int | None = None,
    budget_inr: float | None = None,
    blocked_topics: list[str] | None = None,
    routing_policy: str = "cheapest",
) -> tuple[str, str]:
    """Create a team, its policy row and one API key atomically.

    Returns (team_id, plaintext_api_key). The plaintext key is never stored.
    """
    team_name = name or f"team-{uuid.uuid4().hex[:8]}"
    raw_key = generate_api_key()

    async with get_database_engine().begin() as conn:
        team_id = (
            await conn.execute(
                text("insert into teams (name) values (:n) returning id::text"), {"n": team_name}
            )
        ).scalar_one()
        await conn.execute(
            text(
                "insert into team_policies (team_id, routing_policy, blocked_topics, budget_inr) "
                "values (cast(:t as uuid), :p, :b, :inr)"
            ),
            {"t": team_id, "p": routing_policy, "b": blocked_topics or [], "inr": budget_inr},
        )
        await conn.execute(
            text(
                "insert into api_keys (team_id, key_prefix, key_hash, rpm) "
                "values (cast(:t as uuid), :pre, :h, coalesce(:rpm, 60))"
            ),
            {
                "t": team_id,
                "pre": raw_key[: len(KEY_PREFIX) + 4],
                "h": hash_api_key(raw_key),
                "rpm": rpm,
            },
        )
    return team_id, raw_key
