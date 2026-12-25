import asyncio

from app.core.database import check_database, close_database
from app.core.redis_client import check_redis, close_redis


async def main():
    try:
        print("Checking PostgreSQL...")
        database_ok = await check_database()
        print(f"PostgreSQL: {'CONNECTED' if database_ok else 'FAILED'}")

        print("\nChecking Redis / Memurai...")
        redis_ok = await check_redis()
        print(f"Redis: {'CONNECTED' if redis_ok else 'FAILED'}")

    except Exception as exc:
        print(f"\nConnection error: {type(exc).__name__}: {exc}")

    finally:
        await close_database()
        await close_redis()


if __name__ == "__main__":
    asyncio.run(main())
