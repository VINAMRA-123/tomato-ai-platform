from redis.asyncio import Redis

from app.core.config import get_settings


redis_client: Redis | None = None


def get_redis_client() -> Redis:
    global redis_client

    if redis_client is None:
        settings = get_settings()

        redis_client = Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )

    return redis_client


async def check_redis() -> bool:
    client = get_redis_client()
    return bool(await client.ping())


async def close_redis() -> None:
    global redis_client

    if redis_client is not None:
        await redis_client.aclose()
        redis_client = None
