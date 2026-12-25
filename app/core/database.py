from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    create_async_engine,
)

from app.core.config import get_settings


engine: AsyncEngine | None = None


def get_database_engine() -> AsyncEngine:
    global engine

    if engine is None:
        settings = get_settings()

        url = make_url(settings.database_url)

        if url.drivername == "postgresql":
            url = url.set(drivername="postgresql+asyncpg")

        query = dict(url.query)

        sslmode = query.pop("sslmode", None)
        query.pop("channel_binding", None)

        url = url.set(query=query)

        connect_args = {}

        if sslmode == "require":
            connect_args["ssl"] = "require"

        engine = create_async_engine(
            url,
            connect_args=connect_args,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
            pool_recycle=1800,
        )

    return engine


async def check_database() -> bool:
    db_engine = get_database_engine()

    async with db_engine.connect() as connection:
        result = await connection.execute(text("SELECT 1"))
        return result.scalar_one() == 1


async def close_database() -> None:
    global engine

    if engine is not None:
        await engine.dispose()
        engine = None
