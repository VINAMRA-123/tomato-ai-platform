"""Runs an eval: every (prompt version x model x item) goes through the gateway itself.

The calls are real client calls to this app's own /v1/chat/completions (in-process, over
an ASGI transport) with the CALLER's API key, so an eval is subject to the same auth, rate
limit, budget, PII guardrails, tracing and ledger as any other traffic, and what it
measures is what production would see. Two settings make results comparable:
temperature 0, and X-Tomato-Cache: bypass (a cache hit would score the cache, not the model).

Runs are background tasks. They are NOT durable: if the process restarts, the run is
marked failed ("interrupted") at the next start instead of staying 'running' forever.
"""

import asyncio
import json
import logging
import time

import httpx
from sqlalchemy import text

from app.core.database import get_database_engine
from app.evals.scoring import is_exact, is_lenient, summarise

logger = logging.getLogger("tomato.evals")
CONCURRENCY = 3
MAX_RATE_LIMIT_RETRIES = 6
_jobs: set[asyncio.Task] = set()


async def _update(run_id: str, **columns) -> None:
    sets = ", ".join(f"{k} = cast(:{k} as jsonb)" if k in ("progress", "results") else f"{k} = :{k}" for k in columns)
    values = {k: json.dumps(v) if k in ("progress", "results") else v for k, v in columns.items()}
    async with get_database_engine().begin() as conn:
        await conn.execute(text(f"update eval_runs set {sets} where id = cast(:id as uuid)"), {**values, "id": run_id})


async def _call(client: httpx.AsyncClient, auth_header: str, cfg: dict, version: int, model: str, item) -> dict:
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": cfg["max_tokens"],
        "tomato": {"prompt": cfg["prompt"], "version": version, "variables": {cfg["input_variable"]: item.input}},
    }
    headers = {"Authorization": auth_header, "X-Tomato-Cache": "bypass"}
    started = time.perf_counter()
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        resp = await client.post("/v1/chat/completions", json=body, headers=headers)
        if resp.status_code == 429 and resp.json().get("error", {}).get("code") in ("rate_limit_exceeded", "provider_rate_limited") and attempt < MAX_RATE_LIMIT_RETRIES:
            await asyncio.sleep(min(float(resp.headers.get("retry-after", "1") or 1), 5.0))
            continue
        break
    latency_ms = (time.perf_counter() - started) * 1000
    record = {"item": item.id, "version": version, "model": model, "latency_ms": round(latency_ms, 1)}
    if resp.status_code != 200:
        err = resp.json().get("error", {}) if resp.headers.get("content-type", "").startswith("application/json") else {}
        return {**record, "output": None, "exact": False, "lenient": False, "error": err.get("code") or f"http_{resp.status_code}"}
    output = resp.json()["choices"][0]["message"].get("content") or ""
    usage = resp.json().get("usage") or {}
    served = resp.headers.get("x-tomato-provider")
    pinned_provider = cfg["providers"][model]
    return {
        **record,
        "output": output[:200],
        "exact": is_exact(output, item.expected),
        "lenient": is_lenient(output, item.expected, cfg["labels"]),
        "error": None,
        "tokens": usage.get("total_tokens", 0),
        "cost_inr": float(resp.headers.get("x-tomato-cost-inr", "0") or 0),
        "provider": served,
        "fallback": served != pinned_provider,
    }


async def _run(run_id: str, app, auth_header: str, cfg: dict, items: list) -> None:
    jobs = [(v, m, it) for v in cfg["versions"] for m in cfg["models"] for it in items]
    sem = asyncio.Semaphore(CONCURRENCY)
    records: list[dict] = []
    total = len(jobs)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway", timeout=180) as client:

        async def one(v, m, it):
            async with sem:
                try:
                    rec = await _call(client, auth_header, cfg, v, m, it)
                except Exception as exc:  # a broken call must not kill the whole run
                    logger.exception("eval call failed")
                    rec = {"item": it.id, "version": v, "model": m, "exact": False, "lenient": False, "error": type(exc).__name__, "latency_ms": 0}
                records.append(rec)
                if len(records) % 5 == 0 or len(records) == total:
                    await _update(run_id, progress={"done": len(records), "total": total})

        await asyncio.gather(*(one(*j) for j in jobs))

    summary = summarise(records)
    failures, per_group = [], {}
    for r in sorted(records, key=lambda r: (r["version"], r["model"], r["item"])):
        key = (r["version"], r["model"])
        if not r["exact"] and per_group.get(key, 0) < 5:  # a few examples per column, not 100 rows
            per_group[key] = per_group.get(key, 0) + 1
            failures.append(r)
    await _update(
        run_id,
        status="done",
        results={**summary, "failures": [{k: r.get(k) for k in ("item", "version", "model", "output", "error")} for r in failures]},
        progress={"done": total, "total": total},
        finished_at=_now(),
    )


def _now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)


async def _guarded(run_id: str, app, auth_header: str, cfg: dict, items: list) -> None:
    try:
        await _run(run_id, app, auth_header, cfg, items)
    except asyncio.CancelledError:
        await asyncio.shield(_update(run_id, status="failed", error="interrupted by shutdown", finished_at=_now()))
        raise
    except Exception as exc:
        logger.exception("eval run %s failed", run_id)
        await _update(run_id, status="failed", error=f"{type(exc).__name__}: {exc}"[:500], finished_at=_now())


def start(run_id: str, app, auth_header: str, cfg: dict, items: list) -> None:
    task = asyncio.get_running_loop().create_task(_guarded(run_id, app, auth_header, cfg, items))
    _jobs.add(task)
    task.add_done_callback(_jobs.discard)


async def cancel_all() -> None:
    """Shutdown: stop running evals (each marks itself failed) instead of waiting minutes for them."""
    for task in list(_jobs):
        task.cancel()
    await asyncio.gather(*list(_jobs), return_exceptions=True)


async def fail_interrupted() -> int:
    """Startup: runs left 'running' by a previous process can never finish."""
    async with get_database_engine().begin() as conn:
        result = await conn.execute(
            text("update eval_runs set status = 'failed', error = 'interrupted by restart', finished_at = now() where status = 'running'")
        )
        return result.rowcount
