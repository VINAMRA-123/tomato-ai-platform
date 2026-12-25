"""Apply database migrations.  Usage:  python -m scripts.migrate"""

import asyncio

from app.core.database import close_database, get_database_engine
from app.core.migrate import run_migrations


async def main() -> None:
    applied = await run_migrations(get_database_engine())
    print("Applied:", ", ".join(applied) if applied else "nothing (already up to date)")
    await close_database()


if __name__ == "__main__":
    asyncio.run(main())
