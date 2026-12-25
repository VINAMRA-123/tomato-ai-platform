"""Tiny SQL migration runner.

Applies migrations/*.sql in filename order, once each, inside a transaction,
and records them in schema_migrations. Plain SQL keeps it dependency-free and
easy to explain; Alembic is overkill for ~6 additive migrations.
"""

from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


async def run_migrations(engine: AsyncEngine, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply pending migrations and return the names that were applied."""
    applied_now: list[str] = []

    async with engine.begin() as conn:
        await conn.execute(
            text(
                "create table if not exists schema_migrations ("
                "name text primary key, applied_at timestamptz not null default now())"
            )
        )
        # Serialize concurrent runners (e.g. two instances booting together).
        await conn.execute(text("select pg_advisory_xact_lock(727274)"))

        done = {row[0] for row in await conn.execute(text("select name from schema_migrations"))}

        for path in sorted(directory.glob("*.sql")):
            if path.name in done:
                continue
            raw = await conn.get_raw_connection()
            # asyncpg's execute() without parameters accepts multi-statement SQL.
            await raw.driver_connection.execute(path.read_text(encoding="utf-8"))
            await conn.execute(
                text("insert into schema_migrations (name) values (:n)"), {"n": path.name}
            )
            applied_now.append(path.name)

    return applied_now
