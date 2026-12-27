# Tomato AI Platform: Architecture

This document describes what is built and deployed. Things that were considered but not built are
listed at the end, so nothing here claims more than the code does.

## 1. Decisions

| Topic | Decision | Why |
|---|---|---|
| Providers | Groq and Gemini through their OpenAI-compatible endpoints (model names come from `GROQ_MODEL` / `GEMINI_MODEL`); a hidden `mock` provider for tests and load tests | Both speak the OpenAI dialect, so adapters are thin. Two independent providers make fallback real. The mock keeps tests from spending free quota |
| Language / framework | Python 3.12, FastAPI, httpx (async), SQLAlchemy async + asyncpg, redis-py (asyncio) | One language, one process |
| Database | Postgres (Neon free) is the durable truth: teams, keys, policies, ledger, traces, cache backup, prompts, evals, demo orders | Survives restarts; no card needed |
| Redis | Redis-compatible store (Render Key Value in production, Memurai locally) for rate windows, budget counters, breaker state, auth cache and the trace stream. Needs Lua scripts and Streams; `GET /health/redis-features` checks both | Atomic operations across concurrent requests |
| Embeddings | `fastembed` (`BAAI/bge-small-en-v1.5`) locally; `EMBEDDER=hash` (lexical hash embedder, no download) on the free host | The free host has 512 MB RAM and about 0.1 CPU |
| Semantic cache search | In-memory numpy index per team, rebuilt from the `cache_entries` table at startup | The hot path never waits on Postgres |
| Dashboard | One HTML page served by FastAPI at `/dashboard` (read-only), optionally protected by `DASHBOARD_TOKEN` | No separate front-end build |
| Hosting | Render free web service + Render free Key Value + Neon, all at no cost. See `docs/DEPLOY.md` | Zero budget |
| Migrations | Plain SQL files in `migrations/`, applied at startup and by `python -m scripts.migrate`, tracked in `schema_migrations` | Small and easy to read |

## 2. Topology

```
 clients ──► FastAPI app (one process, app/main.py)
              ├─ /v1/chat/completions, /v1/models        data plane
              ├─ /v1/prompts, /v1/evals                  prompt registry and eval runs
              ├─ /v1/agents/refund, /agent/refund        refund agent (same handler)
              ├─ /api/eval/team, /api/eval/providers     competition hooks (TOMATO_EVAL_HOOKS=1)
              ├─ /dashboard, /api/dashboard/*            read-only dashboard
              └─ /health, /health/ready, /health/breakers, /health/traces, /health/redis-features

 gateway ──► Groq / Gemini   (httpx, streaming)
 gateway ──► Redis           (rate windows, budget counters, breaker state, auth cache, trace stream)
 gateway ──► in-memory index (semantic cache), backed up to Postgres
 trace worker (task inside the same process): Redis stream ─► consumer group ─► Postgres `traces`
 eval runs (task inside the same process):    calls the gateway ─► Postgres `eval_runs`
```

There is one deployable process. The trace worker and eval runs are background asyncio tasks in it,
not separate services.

## 3. Hot path: `POST /v1/chat/completions`

1. **Auth.** Hash the bearer key and look it up in the Redis cache (30 s). Postgres is read only on a miss.
2. **RPM limit.** Redis Lua sliding window per key. Over the limit: 429 with `Retry-After`.
3. **Prompt resolve** (optional). `"tomato": {"prompt": "name"}` renders the promoted version.
4. **Guardrails in.** Check the team's blocked topics (blocked: 400 `blocked_topic`), then redact PII (phone, email, Aadhaar, PAN, Devanagari digits).
5. **Cache lookup.** Exact then semantic. A hit is returned at once, as JSON or replayed as SSE.
6. **Budget reserve** (Lua, atomic). Reserve the worst-case tokens and ₹. If either does not fit: 429 `budget_exceeded`.
   If a team has a limit and Redis or the ledger is unreachable: 503 `budget_unavailable`, never a free pass.
7. **Route.** Build the candidate chain by the team's policy, skipping providers whose breaker is open.
8. **Call the provider** with retries, backoff and fallback (section 4). Stream through the output redactor.
9. **The hot path ends** when the last SSE byte (`data: [DONE]`) is flushed or the JSON body is sent.
10. **Background, after the response.** Settle the budget with real usage, write the cache entry, update the breaker
    and latency EWMA, and `XADD` the trace event.

Response headers include `X-Tomato-Provider`, `X-Tomato-Model`, `X-Tomato-Cache`, `X-Tomato-Attempts`,
`X-Tomato-Tokens` and `X-Tomato-Cost-Inr`. Error bodies are OpenAI-style: `{"error": {"message", "type", "code"}}`.

## 4. Routing and resilience

- **Policies** per team (`cheapest`, `fastest`, `best_quality`), overridable per request with `X-Tomato-Policy`.
  `model: "auto"` or any unknown model name routes by policy. A known model name pins the first choice.
- **Fallback and retries:** 429, 5xx, connect errors and timeouts move on to the next candidate; transient errors get
  jittered backoff retries. Settings (`MAX_ATTEMPTS`, `RETRY_BACKOFF_BASE_MS`, timeouts) are in `app/core/config.py`.
- **Streaming rule.** Before the first chunk reaches the client, failures fall back freely. After the first chunk the
  gateway never switches provider: it ends the stream with an error event and `[DONE]`.
- **Chaos.** `X-Tomato-Chaos: fail-provider=<name>` makes that provider fail for that request only. It is honoured only
  when `TOMATO_EVAL_HOOKS=1`, and it counts toward the real breaker.
- **Circuit breaker** (per provider, state in Redis, changed by Lua so concurrent requests agree):
  closed counts failures in a rolling 30 s window; 5 failures open it for a 20 s cooldown; after the cooldown exactly one
  probe request is allowed (half-open); a successful probe closes it, a failed one re-opens it with a doubled cooldown
  (cap 120 s). If every provider is open, the router still tries one rather than failing hard.

## 5. Budgets and rate limits

- Counters live in Redis (₹ and tokens, per team). They are rebuilt from the Postgres `usage_ledger` when missing
  (first request, Redis restart, TTL).
- **Reserve** a worst-case estimate (input size + `max_tokens`, priced at the most expensive candidate) in one Lua
  script, so concurrent requests see each other's reservations and a team cannot overshoot. **Settle** afterwards with the
  provider-reported usage and hand back the unused part; **release** the whole estimate if nothing was consumed.
- Money is integer micro-rupees: list prices are ₹ per million tokens, so `tokens x price` needs no floating point.
- A cache hit costs nothing and writes a zero-cost ledger row.
- Rebuilding a counter adds the in-flight reservations of the same process, so it is exact for one gateway process only.
- Errors: `429 rate_limit_exceeded` (with `Retry-After`), `429 budget_exceeded` (with `budget_kind`), `503 budget_unavailable`.

## 6. Semantic cache

A request is eligible when the team has the cache on, it has no tools, it is not a chaos or `X-Tomato-Cache: bypass`
request, and only complete text answers (`finish_reason: stop`, no tool calls) are stored.

- **Scope hash** over everything except the last user message: system prompt, earlier turns, model, temperature,
  `max_tokens`, response format and prompt version. Only entries with an identical scope are candidates.
- **Isolation.** Entries are per team; there is no cross-team lookup path.
- **Match.** Cosine similarity at or above the team's threshold (default 0.95), plus a discriminator guard: two questions
  count as different unless they contain the same numbers and the same negation words.
- **Storage.** Only redacted text is stored. Entries expire (team TTL) and each team has an entry cap.
  The in-memory index is backed up in `cache_entries` and reloaded at startup.
- A cache hit is re-served with a fresh `chatcmpl-` id and replayed as SSE when `stream: true`.

## 7. Guardrails

- **PII redaction** on input (before cache, provider and logs) and on streamed output (a held-back tail makes sure a number
  split across chunks is still caught). Tokens: `[PHONE]`, `[EMAIL]`, `[AADHAAR]`, `[PAN]`.
- **Blocked topics:** per-team list, matched against the request; blocked requests get a 400.
- **JSON schema:** with `response_format.json_schema` the reply is validated with `jsonschema`; on failure one repair
  retry is made; if it still fails the request returns an error.
- Traces and the ledger hold metadata only (counts, ids, latency, cost), never prompt or reply text.

## 8. Trace pipeline

1. The request path builds one small event and hands it to a background task. At most 1000 of those tasks exist at once;
   beyond that a trace is dropped and counted.
2. The task does `XADD` to the Redis stream `tomato:traces` (approximate `MAXLEN` cap). If Redis is down the trace is
   dropped and counted. This hop is at-most-once on purpose: observability must not take the product down.
3. The worker reads through a consumer group and batch-inserts into Postgres (`on conflict do nothing`, so redelivery is
   harmless). An entry is acknowledged only when its row is stored or it was moved to the dead-letter stream
   `tomato:traces:dead`. Database outages leave entries pending without using up their retries; bad rows are retried
   5 times then dead-lettered; malformed payloads are dead-lettered at once. Entries a crashed worker read but never
   acknowledged are reclaimed with `XAUTOCLAIM`, at startup and periodically.
4. `GET /health/traces` shows written, retrying, dead-lettered, pending and producer-dropped counts. `/dashboard` reads
   Postgres for p50/p95 latency, error rate, spend by team and cache hit rate.

## 9. Prompt registry and evals

- Prompts have immutable numbered versions with `{{variable}}` templates, a promote/rollback operation and an audit trail
  (`prompt_events`). Promotion takes effect without a deploy.
- Eval runs score a prompt version x model matrix on a 25-item labelled ticket set (including Hindi/Hinglish) and store
  results in `eval_runs`. Calls go through the gateway with the cache bypassed.

## 10. Refund agent

- `POST /agent/refund` (and the same handler at `POST /v1/agents/refund`). Body: `customer_id` and `ticket` (or `message`).
- A tool loop of at most 6 model calls, made **through this gateway** with the caller's own key, so every call is
  authenticated, limited, budgeted, redacted and traced like normal traffic. Each run sends `X-Tomato-Session`.
- Tools: `get_order`, `check_refund_eligibility`, `issue_refund`, `escalate_to_human`, on a demo `orders` / `refunds`
  table that is seeded per team.
- **Policy is enforced in code (`app/agent/orders.py`), not by the model:** delivered, within 7 days, not already refunded,
  not in a non-refundable category (`gift_card`, `digital_goods`, an assumption). Refunds up to ₹2,000 are issued
  automatically; above that they are escalated to a human. One refund record per order makes it idempotent.
- Response: `decision` (`refund_issued`, `escalated`, `no_refund`, `incomplete`, `error`), `summary`, `tool_calls`,
  `session_id`.

## 11. Database tables

`teams`, `api_keys` (sha256 hashes), `team_policies` (routing policy, budgets, blocked topics, cache settings),
`usage_ledger`, `traces`, `cache_entries`, `prompts`, `prompt_versions`, `prompt_events`, `eval_runs`, `orders`,
`refunds`, `schema_migrations`. The exact definitions are in `migrations/*.sql`.

## 12. Repo layout

```
app/            main.py, api/routes, agent, core, evals, guardrails, providers, schemas, services
migrations/     001..005 SQL files
scripts/        migrate.py, smoke_live.py (real keys), loadtest.py + loadtest_server.py, check_*.py
tests/          pytest suite (Postgres + Redis, mock provider)
docs/DEPLOY.md  Render deployment
render.yaml     Render blueprint (web service + Key Value)
.github/workflows/ci.yml
```

## 13. Walkthrough answers

- **Where does the hot path end?** At the last SSE byte flushed to the client. Settlement, cache writes, breaker updates and
  traces happen after, off the client's clock.
- **How does the breaker open and close?** Section 4: 5 failures in 30 s open it, a 20 s cooldown goes half-open, one probe
  decides.
- **How does the cache avoid wrong answers?** Team isolation, a scope hash, a similarity threshold, a number/negation guard,
  skip rules for tools and bypass, only complete answers stored, and a TTL (section 6).
- **What breaks first at 10x?** The single event loop's CPU (about 0.1 CPU on the free host), then free provider quotas,
  then the small Redis instance and trace insert throughput. Fixes: several replicas (rate, budget and breaker state is
  already in Redis, the cache index is not), a managed vector index, batched trace inserts, paid provider tiers.

## 14. Known limits

- The load-test target (gateway overhead p95 under 50 ms at 50 concurrent streams) is **not demonstrated**; measured numbers
  and method are in the README.
- One process, one region. The semantic-cache index is per process.
- Free Key Value is in memory: a restart loses rate windows, the trace backlog and the hot cache index.
- The free web service may sleep after 15 minutes idle; an external pinger on `/health` can keep it warm.
- Catalog prices are list prices written from memory at a fixed `USD_INR`.

## 15. Not built

Shadow traffic, A/B routing, an MCP server, a separate admin UI, Docker, Caddy, pgvector, and separate control-plane,
trace-worker, eval-runner and refund-agent processes. Earlier plans mentioned them; this version does not.
