"""Load test: N concurrent SSE streams through the gateway.

Needs a server with ENABLE_MOCK_PROVIDER=1 and TOMATO_EVAL_HOOKS=1 (the mock provider has
no latency of its own, so client latency is almost entirely gateway overhead).

  python -m scripts.loadtest --base http://127.0.0.1:8000 --streams 50 --rounds 6 --provider-ms 400
  --mode burst   : `streams` requests start at the same instant, `rounds` times (worst case)
  --mode steady  : `streams` workers each send the next request as soon as the last one ends,
                   for --seconds (50 streams in flight all the time)
--provider-ms is the MOCK_LATENCY_MS the server was started with; it is subtracted from the
client's time-to-first-chunk to give "overhead" (everything except simulated provider time).
Optional: --dashboard-token T also prints the trace-based overhead_p95 (a narrower measure).
Against scripts.loadtest_server the server-side ASGI timing (/__timing) is printed too.
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


async def one_stream(client: httpx.AsyncClient, key: str, i: int) -> tuple[float, float, int, bool]:
    body = {"model": "mock/echo", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"load test message {i} " + "word " * 40}]}
    start = time.perf_counter()
    ttfb = None
    chunks = 0
    done = False
    async with client.stream("POST", "/v1/chat/completions", json=body,
                             headers={"Authorization": f"Bearer {key}", "X-Tomato-Cache": "bypass"}) as r:
        if r.status_code != 200:
            await r.aread()
            return 0.0, time.perf_counter() - start, r.status_code, False
        async for line in r.aiter_lines():
            if line.startswith("data:"):
                if ttfb is None:
                    ttfb = time.perf_counter() - start
                chunks += 1
                done = line.strip() == "data: [DONE]"
    return (ttfb or 0.0) * 1000, (time.perf_counter() - start) * 1000, 200, done


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--streams", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--dashboard-token", default=None)
    ap.add_argument("--mode", choices=["burst", "steady"], default="burst")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--provider-ms", type=float, default=0.0)
    a = ap.parse_args()

    limits = httpx.Limits(max_connections=a.streams + 10)
    async with httpx.AsyncClient(base_url=a.base, timeout=60, limits=limits) as c:
        key = (await c.post("/api/eval/team", json={"rpm": 100000, "budget_inr": 1000})).json()["api_key"]
        await asyncio.gather(*[one_stream(c, key, i) for i in range(5)])  # warm-up, not counted
        await c.post("/__timing/reset")  # forget the warm-up requests (404 on a plain server; harmless)
        ttfbs, totals, bad = [], [], 0

        def record(res):
            nonlocal bad
            for ttfb, total, status, done in res:
                if status != 200 or not done:
                    bad += 1
                else:
                    ttfbs.append(ttfb)
                    totals.append(total)

        wall = time.perf_counter()
        if a.mode == "burst":
            for r in range(a.rounds):  # each round = `streams` simultaneous streams
                record(await asyncio.gather(*[one_stream(c, key, r * a.streams + i) for i in range(a.streams)]))
        else:
            deadline = time.perf_counter() + a.seconds

            async def worker(w: int):
                n = 0
                while time.perf_counter() < deadline:
                    record([await one_stream(c, key, w * 100000 + n)])
                    n += 1

            await asyncio.gather(*[worker(w) for w in range(a.streams)])
        wall = time.perf_counter() - wall
        n = len(totals) + bad
        print(f"mode={a.mode} streams={a.streams} requests={n} failed={bad} error_rate={bad / n:.2%} "
              f"wall={wall:.1f}s throughput={n / wall:.0f} req/s")
        over = [max(t - a.provider_ms, 0.0) for t in ttfbs]
        for name, v in (("client TTFT ms", ttfbs), (f"client overhead ms (TTFT-{a.provider_ms:g})", over),
                        ("client total stream ms", totals)):
            print(f"{name:34s} p50={statistics.median(v):7.1f}  p95={pct(v, .95):7.1f}  p99={pct(v, .99):7.1f}  max={max(v):7.1f}")
        r = await c.get("/__timing")
        t = r.json() if r.status_code == 200 else None
        if t:
            print("server ASGI overhead ms (arrival at app -> first chunk sent, minus provider):", json.dumps(t))
        if a.dashboard_token:
            await asyncio.sleep(3)  # let the trace worker flush
            h = {"Authorization": f"Bearer {a.dashboard_token}"}
            s = (await c.get("/api/dashboard/summary", params={"window_minutes": 10}, headers=h)).json()
            print("server-side overhead_p95 ms:", json.dumps(s.get("overall", s).get("overhead_p95")))


if __name__ == "__main__":
    asyncio.run(main())
