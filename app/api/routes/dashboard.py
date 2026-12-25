"""Dashboard: JSON endpoints plus one self-contained HTML page.

Numbers come from the `traces` table (written asynchronously by the trace worker), so the
dashboard lags the traffic by about a second and costs the request path nothing.
Latency percentiles are over requests that were SERVED (status < 400); the error rate
counts every traced request. No prompt or reply text is ever stored, so nothing here can
expose conversation content.

If DASHBOARD_TOKEN is set, every dashboard route needs it (Authorization: Bearer <t> or
?token=<t>). If it is unset the dashboard is open, which is fine for a demo of
aggregate numbers but should not be left that way for real data.
"""

import hmac
from pathlib import Path

from fastapi import APIRouter, Depends, Header, Query
from fastapi.responses import HTMLResponse
from sqlalchemy import text

from app.core.config import Settings, get_settings
from app.core.database import get_database_engine
from app.core.errors import GatewayError

router = APIRouter()
_PAGE = Path(__file__).resolve().parent.parent / "dashboard.html"


def require_dashboard_token(
    settings: Settings = Depends(get_settings),
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> None:
    if settings.dashboard_token is None:
        return
    supplied = token or (authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else "")
    if not hmac.compare_digest(supplied.encode(), settings.dashboard_token.get_secret_value().encode()):
        raise GatewayError(401, "invalid_dashboard_token", "Dashboard token required.", "authentication_error")


_W = "ts > now() - make_interval(mins => :w)"
_PCT = (
    "percentile_cont(0.5) within group (order by latency_ms) filter (where status < 400) as p50, "
    "percentile_cont(0.95) within group (order by latency_ms) filter (where status < 400) as p95, "
    "percentile_cont(0.99) within group (order by latency_ms) filter (where status < 400) as p99"
)
_COMMON = (
    "count(*) as requests, count(*) filter (where status >= 400) as errors, "
    "coalesce(sum(cost_micro_inr), 0) as cost_micro, "
    "coalesce(sum(prompt_tokens + completion_tokens), 0) as tokens, "
    "count(*) filter (where cache = 'hit') as cache_hits, "
    "count(*) filter (where cache in ('hit', 'miss')) as cacheable"
)


def _clean(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if hasattr(v, "__float__") and not isinstance(v, (int, bool)):
            v = round(float(v), 2)
        out[k] = v
    requests = out.get("requests") or 0
    if "errors" in out:
        out["error_rate"] = round(out["errors"] / requests, 4) if requests else 0.0
    if "cache_hits" in out:
        out["cache_hit_rate"] = round(out["cache_hits"] / out["cacheable"], 4) if out.get("cacheable") else None
    if "cost_micro" in out:
        out["spend_inr"] = round(out.pop("cost_micro") / 1e6, 6)
    return out


@router.get("/api/dashboard/summary", dependencies=[Depends(require_dashboard_token)])
async def summary(window_minutes: int = Query(60, ge=1, le=7 * 24 * 60)):
    p = {"w": window_minutes}
    async with get_database_engine().connect() as conn:
        async def rows(sql: str):
            return [dict(r._mapping) for r in await conn.execute(text(sql), p)]

        overall = (await rows(f"select {_COMMON}, {_PCT}, percentile_cont(0.95) within group (order by overhead_ms) as overhead_p95 from traces where {_W}"))[0]
        teams = await rows(
            f"select t.name as team, {_COMMON}, {_PCT} from traces join teams t on t.id = traces.team_id "
            f"where {_W} group by t.name order by sum(cost_micro_inr) desc, count(*) desc limit 100"
        )
        providers = await rows(
            f"select provider, {_COMMON}, {_PCT} from traces where {_W} and provider is not null "
            f"group by provider order by count(*) desc"
        )
        errors = await rows(
            f"select coalesce(error_code, 'http_' || status) as error, count(*) as count from traces "
            f"where {_W} and status >= 400 group by 1 order by count(*) desc limit 10"
        )
        series = await rows(
            f"select to_char(date_trunc('minute', ts), 'HH24:MI') as minute, count(*) as requests, "
            f"count(*) filter (where status >= 400) as errors, "
            f"percentile_cont(0.95) within group (order by latency_ms) filter (where status < 400) as p95 "
            f"from traces where {_W} group by date_trunc('minute', ts) order by date_trunc('minute', ts)"
        )
    return {
        "window_minutes": window_minutes,
        "overall": _clean(overall),
        "teams": [_clean(r) for r in teams],
        "providers": [_clean(r) for r in providers],
        "errors": errors,
        "series": [_clean(r) for r in series],
    }


@router.get("/api/dashboard/recent", dependencies=[Depends(require_dashboard_token)])
async def recent(limit: int = Query(30, ge=1, le=200)):
    async with get_database_engine().connect() as conn:
        result = await conn.execute(
            text(
                "select request_id, to_char(ts, 'HH24:MI:SS') as time, status, error_code, provider, model, "
                "latency_ms, overhead_ms, cache, attempts from traces order by ts desc limit :n"
            ),
            {"n": limit},
        )
        return {"requests": [_clean(dict(r._mapping)) for r in result]}


@router.get("/dashboard", response_class=HTMLResponse, dependencies=[Depends(require_dashboard_token)])
async def dashboard_page() -> str:
    return _PAGE.read_text(encoding="utf-8")
