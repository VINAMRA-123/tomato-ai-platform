import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.agents import contract_router as agent_contract_router
from app.api.routes.agents import router as agents_router
from app.api.routes.chat import router as chat_router
from app.api.routes.dashboard import router as dashboard_router
from app.api.routes.eval_hooks import router as eval_router
from app.api.routes.evals import router as evals_router
from app.api.routes.health import router as health_router
from app.api.routes.prompts import router as prompts_router
from app.api.routes.models import router as models_router
from app.api.routes.status import router as status_router
from app.core.background import drain
from app.core.config import get_settings
from app.core.database import close_database, get_database_engine
from app.core.errors import register_error_handlers
from app.core.migrate import run_migrations
from app.evals import runner as eval_runner
from app.core.redis_client import close_redis, get_redis_client
from app.providers.registry import build_registry
from app.services.cache import SemanticCache
from app.services.embedder import build_embedder
from app.services.limits import build_limits
from app.services.resilience import build_resilience
from app.services.traces import TraceRecorder, TraceWorker

logger = logging.getLogger("tomato")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    # Creating the engine/client does not connect; /health/ready verifies connectivity.
    engine = get_database_engine()
    get_redis_client()
    app.state.registry = build_registry(settings)
    app.state.resilience = build_resilience(settings)
    app.state.limits = build_limits(settings)
    app.state.tracer = TraceRecorder(settings.traces_enabled, settings.trace_stream_maxlen)
    app.state.trace_worker = TraceWorker(settings.trace_batch_size, settings.trace_block_ms)
    embedder = await build_embedder(settings.embedder, settings.fastembed_model)
    app.state.cache = SemanticCache(embedder, settings.cache_max_entries_per_team)
    logger.info("semantic cache using embedder %s", embedder.name)

    try:
        applied = await run_migrations(engine)
        if applied:
            logger.info("applied migrations: %s", applied)
    except Exception:
        # Do not crash the process: /health/ready will report the database as down.
        logger.exception("could not run migrations at startup")
    else:
        try:
            if await eval_runner.fail_interrupted():
                logger.warning("marked eval runs interrupted by a restart as failed")
        except Exception:
            logger.exception("could not clean up interrupted eval runs")
        try:
            warmed = await app.state.cache.warm(settings.cache_warm_limit)
            logger.info("warmed semantic cache with %d entries", warmed)
        except Exception:
            logger.exception("could not warm the semantic cache")
    if settings.traces_enabled:
        app.state.trace_worker.start()

    yield

    await eval_runner.cancel_all()  # evals can take minutes: stop them, do not wait
    await drain()  # let in-flight bookkeeping (latency, breaker, trace emits) finish
    await app.state.trace_worker.stop()
    await app.state.registry.aclose()
    await close_database()
    await close_redis()


app = FastAPI(
    title="Tomato AI Platform",
    description="An LLM gateway built for reliable AI applications.",
    version="0.1.0",
    lifespan=lifespan,
)

register_error_handlers(app)


@app.get("/", include_in_schema=False)
async def homepage():
    return {
        "name": "Tomato AI Platform",
        "description": "An OpenAI-compatible LLM gateway for reliable AI applications.",
        "documentation": "/docs",
        "health": "/health",
        "readiness": "/health/ready",
        "models": "/v1/models",
    }

app.include_router(health_router)
app.include_router(chat_router)
app.include_router(models_router)
app.include_router(eval_router)
app.include_router(status_router)
app.include_router(dashboard_router)
app.include_router(prompts_router)
app.include_router(evals_router)
app.include_router(agents_router)
app.include_router(agent_contract_router)
