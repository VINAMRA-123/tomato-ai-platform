"""The gateway wrapped in a pure-ASGI timer, for load tests only (not used in production).

  uvicorn scripts.loadtest_server:app --port 8000

For every POST /v1/chat/completions it records, from the moment uvicorn hands the request to the
ASGI app until the FIRST response-body chunk is sent (the first SSE chunk), in milliseconds.
That span includes routing, body parsing, auth, the whole handler and event-loop queueing from
that point on. It cannot see time spent before uvicorn calls the app (socket accept, HTTP parsing),
so the client-side numbers from scripts.loadtest remain the outer bound.

GET /__timing returns percentiles; the nominal provider time (MOCK_LATENCY_MS) is subtracted.
"""

import json
import os
import time

from app.main import app as _gateway

_first_chunk_ms: list[float] = []
_PROVIDER_MS = float(os.environ.get("MOCK_LATENCY_MS", "0"))


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))] if ordered else float("nan")


async def app(scope, receive, send):
    if scope["type"] != "http":
        return await _gateway(scope, receive, send)
    if scope["path"] == "/__timing/reset":
        _first_chunk_ms.clear()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        return await send({"type": "http.response.body", "body": b"ok"})
    if scope["path"] == "/__timing":
        raw = [round(v - _PROVIDER_MS, 3) for v in _first_chunk_ms]
        body = json.dumps({"n": len(raw), "provider_ms_nominal": _PROVIDER_MS,
                           "overhead_ms": {"p50": _pct(raw, .5), "p95": _pct(raw, .95), "p99": _pct(raw, .99)}}).encode()
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
        return await send({"type": "http.response.body", "body": body})
    if scope["path"] != "/v1/chat/completions" or scope["method"] != "POST":
        return await _gateway(scope, receive, send)

    t0 = time.perf_counter()
    seen = False

    async def timed_send(message):
        nonlocal seen
        if not seen and message["type"] == "http.response.body" and message.get("body"):
            seen = True
            _first_chunk_ms.append((time.perf_counter() - t0) * 1000)
        await send(message)

    await _gateway(scope, receive, timed_send)
