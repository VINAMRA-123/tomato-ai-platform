from sqlalchemy import text

from app.core.database import get_database_engine
from app.core.migrate import run_migrations


async def test_schema_exists_and_rerun_is_a_noop(client):
    engine = get_database_engine()
    async with engine.connect() as conn:
        tables = {r[0] for r in await conn.execute(text(
            "select table_name from information_schema.tables where table_schema='public'"))}
        applied = [r[0] for r in await conn.execute(text("select name from schema_migrations"))]
    assert {"teams", "api_keys", "team_policies", "schema_migrations", "usage_ledger", "traces", "cache_entries", "prompts", "prompt_versions", "eval_runs", "orders", "refunds"} <= tables
    assert applied == ["001_init.sql", "002_ledger.sql", "003_cache_traces.sql", "004_prompts_evals_agent.sql", "005_order_category.sql"]
    assert await run_migrations(engine) == []
