from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.database import check_database
from app.core.redis_client import check_redis

router = APIRouter()


@router.get("/health")
async def health_check():
    """Liveness check: confirms the API process is responding."""
    return {
        "status": "ok",
        "service": "tomato-ai-platform",
    }


@router.get("/health/ready")
async def readiness_check():
    """Readiness check: verifies required infrastructure."""

    checks = {
        "postgresql": False,
        "redis": False,
    }

    try:
        checks["postgresql"] = await check_database()
    except Exception:
        pass

    try:
        checks["redis"] = await check_redis()
    except Exception:
        pass

    ready = all(checks.values())

    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "not_ready",
            "checks": checks,
        },
    )


@router.get("/health/redis-features")
async def redis_features():
    """Probe the Redis features the gateway depends on (Lua scripts, streams).

    Exists because managed Redis-compatible stores differ; this answers "will the
    rate limiter, breaker, budget and trace worker work here?" from inside the
    deployment. Uses a throwaway key and touches no application data.
    """
    from app.core.redis_client import get_redis_client

    redis = get_redis_client()
    key = "tomato:probe:stream"
    out: dict[str, object] = {}

    async def attempt(name, coro_fn):
        try:
            out[name] = {"ok": True, "detail": await coro_fn()}
        except Exception as exc:  # report, never raise
            out[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}

    async def lua_eval():
        return await redis.eval("return redis.call('INCR', KEYS[1])", 1, "tomato:probe:lua")

    async def lua_evalsha():
        script = redis.register_script("return ARGV[1]")
        return await script(keys=[], args=["pong"])

    async def streams():
        await redis.delete(key)
        await redis.xgroup_create(key, "g", id="0", mkstream=True)
        await redis.xadd(key, {"a": "1"}, maxlen=10, approximate=True)
        got = await redis.xreadgroup("g", "c", {key: ">"}, count=1, block=50)
        n = sum(len(entries) for _, entries in got)
        await redis.delete(key)
        return f"read {n} entry"

    await attempt("lua_eval", lua_eval)
    await attempt("lua_evalsha", lua_evalsha)
    await attempt("streams_consumer_group", streams)
    await redis.delete("tomato:probe:lua")
    all_ok = all(v["ok"] for v in out.values())
    return JSONResponse(status_code=200 if all_ok else 503, content={"all_ok": all_ok, **out})


@router.get("/health/traces")
async def trace_health(request: Request):
    """Trace pipeline counters: what was written, what is retrying, what was dead-lettered,
    how many entries wait in Redis, and how many traces the producer dropped."""
    return {
        **await request.app.state.trace_worker.stats(),
        "producer_dropped": request.app.state.tracer.dropped,
    }
