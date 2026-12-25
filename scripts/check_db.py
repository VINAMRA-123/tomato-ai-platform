import asyncio
import os
from sqlalchemy.ext.asyncio import create_async_engine

async def main():
    url = os.getenv("DATABASE_URL")

    if not url:
        raise RuntimeError("DATABASE_URL is missing")

    url = url.replace("postgresql://", "postgresql+asyncpg://", 1)

    # asyncpg uses ssl instead of sslmode
    url = url.replace("sslmode=require", "ssl=require")

    # Remove unsupported channel_binding parameter if present
    url = url.replace("&channel_binding=require", "")

    engine = create_async_engine(url)

    try:
        async with engine.connect() as conn:
            result = await conn.exec_driver_sql("SELECT version()")
            print("Database connected successfully!")
            print(result.scalar())

    except Exception as e:
        print("Database connection failed:")
        print(type(e).__name__, str(e))

    finally:
        await engine.dispose()

asyncio.run(main())
