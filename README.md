# Tomato AI Platform

**An OpenAI-compatible LLM gateway that teams ship on.** One endpoint, many providers, per-team keys,
budgets, guardrails, a semantic cache, traces and a prompt registry, running on a ₹0 hosting stack.

- Live URL: https://tomato-ai-platform-jkaw.onrender.com  (dashboard at `/dashboard`; the free host sleeps when idle, so the first request after a pause can take about a minute)
- Stack: Python 3.12, FastAPI, httpx, Postgres (Neon), Redis-compatible store (Render Key Value)
- Providers: Groq and Gemini through their OpenAI-compatible APIs (model names set by `GROQ_MODEL` / `GEMINI_MODEL`), plus a hidden `mock` provider for tests and load tests
- Design: see [ARCHITECTURE.md](ARCHITECTURE.md)

## What it does

| Area | What is built |
|---|---|
| API | `POST /v1/chat/completions` with SSE streaming, tools, `stream_options.include_usage`; `GET /v1/models` |
| Auth | Per-team API keys (stored as sha256 hashes, shown once), Redis-cached lookup so the hot path skips Postgres |
| Routing | Policies `cheapest`, `fastest`, `best_quality`; `model: "auto"` or any unknown name routes by the team's policy; a known name pins the first choice |
| Resilience | Fallback on 429 / 5xx / timeout, jittered backoff retries, per-provider circuit breaker in Redis (Lua), mid-stream failure ends the stream with an error event instead of switching providers |
| Chaos | `X-Tomato-Chaos: fail-provider=<name>` fails that provider for the request; the request still succeeds through the other one |
| Limits | Per-key RPM (sliding window), token and ₹ budgets (atomic reserve, then settle with real usage), clear 429s with `Retry-After` / `budget_kind`. A team WITH a limit gets a 503 `budget_unavailable` (not a free pass) if Redis or the ledger read it needs is down; unlimited teams never touch it |
| Guardrails | PII redaction (phone, email, Aadhaar, PAN, Devanagari digits) on input and streamed output; per-team blocked topics; JSON-schema validation with one repair retry |
| Cache | Exact + semantic cache, isolated per team and per scope (prompt version, system message, earlier turns, model, temperature, max_tokens, format); requests with tools skip it |
| Traces | Request path only enqueues; a worker moves Redis stream entries into Postgres and acknowledges an entry only once its row is stored or it is dead-lettered (failed inserts retry, bad payloads go to `tomato:traces:dead`, crashed workers' entries are reclaimed); `GET /health/traces` shows the counters; `/dashboard` shows p50/p95, error rate, spend by team, cache hit rate, and a narrow in-handler overhead figure (see Numbers) |
| Prompts | Immutable versions, promote/rollback without a deploy, audit trail, strict `{{var}}` rendering, `"tomato": {"prompt": "name"}` in chat requests |
| Evals | Prompt version x model matrix on a 25-item labelled ticket set (includes Hindi/Hinglish); results in Postgres |
| Agent | Refund agent at `POST /agent/refund` (same handler as `/v1/agents/refund`; send `ticket` or `message`): tool loop through the gateway, policy enforced in code (not by the model): delivered within 7 days, not already refunded, refundable category; refunds up to ₹2,000 are automatic, above that a human is asked; idempotent |

Competition hooks (only when `TOMATO_EVAL_HOOKS=1`): `POST /api/eval/team` and `GET /api/eval/providers`.

## Architecture

```
 client ──► FastAPI (one process)
              │  1 auth (Redis cache)      5 guardrails in (PII, blocked topics)
              │  2 RPM window (Lua)        6 semantic cache lookup  ──hit──► reply
              │  3 prompt resolve          7 budget reserve (Lua)
              │  4 request validation      8 route + breaker ──► Groq / Gemini
              │                            9 stream through output redactor
              ▼
        last SSE byte flushed  ◄── the hot path ENDS here
              │
              ▼ background (never awaited by the client)
        settle budget with real usage · write cache · update breaker + latency EWMA
        · XADD trace ─► Redis stream ─► worker (consumer group) ─► Postgres `traces`
```

State: **Postgres** is the durable truth (teams, keys, policies, ledger, traces, prompts, evals).
**Redis** holds the fast, rebuildable state (rate windows, budget counters, breaker state, auth cache, trace stream).

## Walkthrough answers

**Where does the hot path end?** At the last SSE byte (`data: [DONE]`) sent to the client. Budget settlement, cache writes,
breaker updates and trace emission run afterwards as background tasks. Auth never touches Postgres on a warm key.

**How does the breaker open and close?** Per provider, state in Redis, changed by Lua scripts so concurrent requests agree.
Closed: failures are counted in a rolling 30 s window. 5 failures open it, and the provider is skipped for a 20 s cooldown.
After the cooldown it is half-open: exactly one request is allowed through as a probe. If the probe succeeds the breaker
closes; if it fails it re-opens with the cooldown doubled (cap 120 s). If every provider is open the router still tries one
rather than failing hard. Note: chaos failures count toward the real breaker, so a burst of chaos requests really opens it.

**How does the cache avoid wrong answers?** Four gates. (1) Team isolation: one team can never read another's entries.
(2) Same scope: everything except the final user message (system prompt, earlier turns, model, temperature, max_tokens,
response format, prompt version) is hashed, and only entries with an identical hash are candidates. (3) Similarity at or above
the team's threshold (0.95 default). (4) A discriminator guard: embeddings are nearly blind to numbers and negation, so two
questions are a miss unless they contain the same numbers and the same negation words ("refund order 1234" vs "5678").
Requests with tools, the chaos header or `X-Tomato-Cache: bypass` skip the cache, and only complete text answers
(`finish_reason: stop`, no tool calls) are stored, as redacted text. Entries expire (TTL) and each team has an entry cap. On the
free host the embedder is a lexical hash (`EMBEDDER=hash`) instead of the `fastembed` model used locally, so paraphrase hits are
less frequent there, not more.

**What breaks first at 10x?** In order: (1) the single event loop's CPU, because everything runs in one Python process
(on the free host that is about 0.1 CPU); (2) free provider quotas (Groq/Gemini rate limits); (3) the small free Redis
instance and trace insert throughput. The semantic-cache index also lives in this one process's memory, so a second
instance would not share it. Fixes: several gateway replicas behind a load balancer (rate, budget and breaker state is already in Redis; the cache index is not), a managed
vector index for the semantic cache, batched trace inserts, paid provider tiers.

## Numbers (measured in a 2-core sandbox, NOT on the free host)

**Result: the target of p95 gateway overhead under 50 ms at 50 concurrent streams is NOT demonstrated.** Measured p95 was
about 53-70 ms for a 50-stream burst and about 125-135 ms with 50 streams continuously in flight.

Method: `scripts/loadtest_server.py` wraps the gateway in a pure-ASGI timer. Overhead = time from the request reaching the
ASGI app to the first SSE chunk being sent, minus the simulated provider time (`MOCK_LATENCY_MS=400`). It therefore includes
routing, body parsing, auth, the handler and event-loop queueing after that point; it excludes only the provider sleep.
It does not see time before uvicorn hands over the request, so the client-side column is the outer bound. The gateway ran
pinned to CPU core 0; the load generator, Redis and Postgres were pinned to core 1 (so the generator did not take CPU
from the gateway, but it does share a core with Redis and Postgres and its own event loop adds some lag to client numbers).
Zero errors in every run below.

| 50 streams, 400 ms provider | gateway overhead p50 / p95 / p99 (server ASGI) | client time-to-first-chunk p50 / p95 / p99 | throughput |
|---|---|---|---|
| Burst (all 50 start together), 3 runs | 4-6 / 53-70 / 63-87 ms | 498-508 / 560-605 / 569-644 ms | about 80 req/s over the whole run |
| Steady (50 always in flight, 20 s), 2 runs | 56-66 / 125-135 / 148-184 ms | 482-493 / 570-587 / 603-607 ms | 100 req/s |

Provider execution time is the fixed 400 ms sleep. Its wake-up delay lands in the overhead column, which is conservative.
CPU cost is about 4.2 ms per streamed request (45 chunks each), the gateway core was about 42% busy in the steady run:
the delay comes from requests arriving and waking together and queueing on one event loop, not from sustained saturation.
One request at a time with no provider delay takes about 5 ms end to end.

The earlier figure of "8.4 ms" came from the trace-based `overhead_ms` (also shown on the dashboard). It starts its clock
inside the handler and subtracts the whole provider call including event-loop wake-up delay, so it understates overhead and
is not the number to quote.

Expected on Render free (not measured): this service gets about 0.1 CPU and 512 MB, against a full core here, so
CPU-bound work will be several times slower and overhead under 50 concurrent streams will be worse than the sandbox
numbers. Treat the sandbox figures as a best case.

Tests: 404 tests (`python -m pytest -q`) against real Postgres and Redis with a scripted mock provider and mutation checks on
the budget, cache, guardrail, prompt and agent logic. Real Groq/Gemini behaviour is covered by `python -m scripts.smoke_live`
(needs real keys), not by the test suite.

## Run locally

```bash
python -m venv .venv && source .venv/Scripts/activate      # Git Bash on Windows
pip install -r requirements.txt
cp .env.example .env     # then fill in DATABASE_URL, REDIS_URL, GROQ_API_KEY, GEMINI_API_KEY
python -m scripts.migrate
uvicorn app.main:app --port 8000
```

Tests need a throwaway database: set `TEST_DATABASE_URL` and `TEST_REDIS_URL` (a separate Neon branch and a spare Redis db), then `python -m pytest -q`.

Quick call:

```bash
KEY=$(curl -s -X POST localhost:8000/api/eval/team -H 'content-type: application/json' -d '{}' | python -c 'import sys,json;print(json.load(sys.stdin)["api_key"])')
curl -N localhost:8000/v1/chat/completions -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"auto","stream":true,"messages":[{"role":"user","content":"hello"}]}'
```

Deploying on Render for ₹0: see [docs/DEPLOY.md](docs/DEPLOY.md).

## Abuse limits (public test hook)

The competition requires `POST /api/eval/team` to be reachable, which means anyone with the URL can mint keys. On the hosted
deployment, teams made through it get a default of 30 RPM and ₹10, and explicit requests are clamped to 300 RPM and ₹100
(`EVAL_TEAM_*` env vars). Budgets use list prices, so ₹10 is a small amount of real provider quota.

## Honest limitations

- The refund category rule is an assumption: `gift_card` and `digital_goods` are never refundable (list in `app/agent/orders.py`). The approved design only says "within category rules".
- The budget counter rebuild remembers in-flight reservations per process, so it is exact for one gateway process only.
- Trace delivery: the gateway-to-Redis hop is at-most-once (a trace is dropped and counted if Redis is down or too many emits are in flight); Redis-to-Postgres is at-least-once with idempotent inserts.

- One process, one region. Rate, budget and breaker state is in Redis so replicas are possible, but the semantic-cache index is per process, and none of this is tested beyond one instance.
- Free Render Key Value is in-memory: a restart loses rate windows, the trace backlog and the hot cache index. Budgets rebuild from the Postgres ledger.
- The free web service may sleep after 15 min idle; an external pinger on `/health` can keep it warm. A cold start takes about a minute.
- Catalog prices are list prices written from memory and converted at a fixed `USD_INR`; verify before relying on spend numbers.
- The semantic-cache similarity thresholds were tuned against a hash embedder in tests, not the real model.
- Not built: shadow traffic, A/B routing, MCP server, a separate admin UI (the dashboard is read-only), Docker.
