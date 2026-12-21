# Tomato AI Platform: Architecture

Status: approved starting point. Zero-cost, Python, 16 GB laptop friendly.

## 1. Constraints and decisions

| Topic | Decision | Why |
|---|---|---|
| Providers | Groq (Llama 3.3 70B) + Gemini (Flash) via their OpenAI-compatible endpoints. Spare: OpenRouter free model | Both speak the OpenAI dialect, so adapters are thin. Two independent providers, so fallback is real |
| Language | Python 3.11, FastAPI, httpx (async), asyncpg, redis-py | One language, fast to build |
| DB | Postgres 16 + pgvector (durable truth). Local: Docker. Prod: Neon free | No card needed |
| Redis | Rate limits, budget counters, breaker state, trace stream, hot config cache | Atomic Lua ops |
| Embeddings | `fastembed` BAAI/bge-small-en-v1.5 (384 dims, local, about 300 MB RAM) | No quota, no network call on hot path |
| Semantic cache search | In-memory numpy index per team, write-behind to pgvector, reloaded on boot | Hot path never waits on Postgres |
| Admin UI | Jinja + HTMX/Alpine + Chart.js (CDN), served by control plane | No Node build, tiny RAM |
| Hosting | One Docker image on Hugging Face Spaces (Docker SDK, port 7860), supervisord + Caddy, embedded Redis, Neon Postgres | No card. Keep-alive via GitHub Actions cron. Verify limits at signup |
| Mock provider | Built-in `mock` provider (hidden from `/api/eval/providers`) | Load tests and CI never burn free quota |

## 2. Topology

```
                      Hugging Face Space (single container, :7860)
 clients ──► Caddy ─┬─ /v1/*            ─► gateway        :8000  (data plane)
 (teams,            ├─ /api/*, /admin/* ─► control-plane  :8001  (admin API + UI + eval hooks)
  refund agent,     └─ /agent/*         ─► refund-agent   :8003
  test harness)
                    gateway ──► Groq / Gemini (httpx, streaming)
                    gateway ──► Redis  (limits, budget, breaker, cache exact, trace stream)
                    gateway ──► in-memory vector index (semantic cache)
                    trace-worker  :(none)  Redis Stream ─► batch insert ─► Postgres
                    eval-runner   :(none)  polls eval_runs ─► calls gateway ─► Postgres
                    Postgres (Neon / local pgvector): teams, keys, policies, prompts,
                                                       traces, ledger, evals, cache backup
```

Processes: gateway, control-plane, trace-worker, eval-runner, refund-agent. Shared code lives in `shared/`.

## 3. Hot path (gateway)

Order of operations for `POST /v1/chat/completions`:

1. Parse body. Start the timer. Read `X-Tomato-Chaos`.
2. **Auth**: hash the bearer key, look it up in the Redis hot cache (TTL 30 s), and fall back to Postgres on a miss.
3. **RPM limit**: Redis Lua sliding window per key. Over the limit returns 429 with `Retry-After`.
4. **Prompt resolve** (optional): `tomato.prompt` resolves to the promoted version from a Redis alias cache.
5. **Guardrails in**: normalize Devanagari digits, redact PII, then check blocked topics (keywords + embedding similarity). A blocked request returns 400.
6. **Cache lookup**: exact hash (Redis), then semantic (in-memory) if eligible. A hit returns immediately, as stream or JSON, with `X-Tomato-Cache: hit-exact|hit-semantic`.
7. **Budget reservation** (Lua, atomic): reserve estimated tokens and ₹. If either is short, return 429 `budget_exceeded`.
8. **Route**: build the candidate chain by policy, minus providers whose breaker is open.
9. **Call provider** with retries, backoff and fallback (section 4). Stream chunks to the client through the chunk-safe output redactor.
10. **Hot path ends** when the last SSE byte (`data: [DONE]`) is flushed, or the JSON body is sent.
11. **After the response** (background, never awaited by the client): reconcile the reservation with real usage, write the exact and semantic cache entries, push the trace event onto the in-process queue, and update the breaker and latency EWMA.

Everything from step 11 onward is off the hot path.

**Gateway overhead definition** (for the load test): `(request received → upstream dispatched) + (last upstream byte → last downstream byte)`. Provider wait time is excluded. It is exposed as `X-Tomato-Overhead-Ms` and stored in the trace.

## 4. Routing and resilience

- **Policies** (per team, overridable per request by header): `cheapest` (price table), `fastest` (EWMA of observed TTFT/latency per model, kept in Redis), `best_quality` (`quality_rank`).
- `model: "auto"` or any unknown model name routes by the team's policy. A known model name pins the first choice, and the policy chain still backs it up.
- **Capability filter**: drop candidates that don't support the requested features (tools, json_schema, context length).
- **Attempt rules**:
  - 429: skip straight to the next provider (no same-provider retry).
  - 5xx, connect error, timeout: retry the same provider once after jittered backoff (150 ms, then 400 ms), then move on.
  - Timeouts: connect 3 s, first byte 12 s, total 45 s. Max 3 attempts in total.
- **Streaming rule**:
  - Before the first chunk reaches the client: retry or fall back freely.
  - After the first chunk: never switch providers. Emit a final SSE `data: {"error": {...}}` plus `[DONE]`, and mark the trace `partial=true`.
- **Chaos**: `X-Tomato-Chaos: fail-provider=<name>` makes that adapter raise a synthetic 503 for that request only. It counts toward the breaker (so the breaker is demoable). Honored only when `TOMATO_EVAL_HOOKS=1`.
- **Circuit breaker** (per provider, state in Redis):
  - CLOSED: count failures in a rolling 30 s window.
  - OPEN: at 5 failures in the window. Provider skipped for a 20 s cooldown.
  - HALF_OPEN: after the cooldown, exactly one probe request is allowed (`SET NX` lock with a 10 s TTL).
  - Probe succeeds: CLOSED, counters reset. Probe fails: OPEN again, with a doubled cooldown (max 120 s).
  - If every provider is open, try the least-recently-opened one anyway rather than hard-fail.

## 5. Budgets and rate limits

- Enforcement counters live in Redis (`budget:{team}:inr`, `budget:{team}:tokens`), seeded from Postgres `usage_ledger` sums on first use and after a Redis restart.
- **Reserve**: estimated input tokens (char/4 heuristic, or tiktoken if cheap) plus `max_tokens` (default cap 1024), priced at the cheapest candidate's rates. The Lua script decrements only if both budgets cover it.
- **Reconcile**: after the response, use provider-reported `usage`. Streams request `stream_options.include_usage`. If a stream dies and usage is missing, estimate from the chars sent. Refund the difference to the counters. Write the `usage_ledger` row (`settled`).
- Cache hits cost ₹0 and tokens 0.
- ₹ cost = tokens × list price (INR per million tokens, from the `models` table, `USD_INR` env constant), even though free tiers cost nothing.
- Errors (OpenAI-style bodies):
  - `429 rate_limit_exceeded` with `Retry-After`
  - `429 budget_exceeded` (with `budget_kind: inr|tokens`)
  - `400 blocked_topic`
  - `401 invalid_api_key`
- Concurrency test: 20 parallel requests against ₹5 remaining must never overspend.

## 6. Semantic cache

Eligible only if all hold: cache enabled for the team, no `tools`/tool-call messages in the request, no tool calls in the response, temperature unset or ≤ the team's `cache_max_temperature` (default 0.3), no PII was detected in the request, the response `finish_reason` is `stop`, and the header `X-Tomato-Cache` is not `bypass`.

- **Scope hash** = sha256(team_id, resolved prompt name+version, system prompt, tools config, response_format, resolved model-pin or "auto"). A lookup compares only within the same scope.
- **Level 1 (exact)**: Redis key `cache:{team}:{scope}:{hash(normalized messages)}`.
- **Level 2 (semantic)**: embed only the last user message plus a hash of the earlier conversation turns. The earlier turns must match exactly. Cosine ≥ the team's threshold (default 0.95).
- TTL per team (default 3600 s). Entries are per-team, so there is no cross-team lookup path.
- **Hit-rate metric**: Redis counters `cache:hits_exact`, `hits_semantic`, `misses`, `skips` per team, exposed in the dashboard and `/metrics`.
- **Safety extras**:
  - Negation or number mismatch guard: if the digit sequences in the two queries differ, treat it as a miss.
  - Short queries (under 4 tokens) are exact-match only.
  - Cached responses are re-served as a new `chatcmpl-` id and replayed as SSE when `stream: true`.

## 7. Guardrails

- **PII input redaction** (before cache, provider and logs): Indian mobile (`(+91|0)?[6-9]\d{9}` with spaces/dashes), email, Aadhaar (`[2-9]\d{3}\s?\d{4}\s?\d{4}`), PAN (`[A-Z]{5}\d{4}[A-Z]`). Devanagari digits (०-९) are normalized to ASCII before matching. Output tokens: `[PHONE]`, `[EMAIL]`, `[AADHAAR]`, `[PAN]`.
- **Output redaction**: same patterns. The streaming redactor holds back a 40-char tail and releases it once more text arrives or the stream ends, so a number split across chunks is still caught.
- **Logs and traces**: only redacted text is ever stored. Trace events carry counts of PII types, never values.
- **Blocked topics**: per-team list. Match is keyword/phrase OR cosine(embedding(message), embedding(topic description)) ≥ 0.55 (tuned on a small test set). Returns 400 `blocked_topic`.
- **JSON schema validation**: when `response_format.json_schema` is present, validate with `jsonschema`. On failure, do one repair retry (append the validation error and ask for corrected JSON only). If it still fails, return 422 `schema_validation_failed` with the last output. For these requests, streaming is buffered internally and emitted after validation (documented).

## 8. Trace pipeline (async)

1. The gateway builds one compact trace event (dict) and does `queue.put_nowait` on a bounded `asyncio.Queue` (size 10 000). A full queue drops the event and increments a `traces_dropped` counter. Requests never wait.
2. A background task in the gateway drains the queue in batches (up to 100 events or 200 ms) and pipelines `XADD` to Redis stream `traces`. Redis errors are retried with backoff, and events are dropped after N tries.
3. `trace-worker` reads via consumer group `workers`, batch-inserts into `traces` with `COPY` or `executemany`, then `XACK`s. Pending entries older than 60 s are reclaimed (`XAUTOCLAIM`). After 5 failed deliveries an entry moves to `traces_dead`.
4. Dashboard queries read from Postgres: p50/p95 latency, error rate, spend by team, cache hit rate, fallback count, provider breakdown.

## 9. Prompt registry and evals

- Prompts have immutable numbered versions. Templates use `{{variable}}` and the declared variables list is validated at request time.
- `prompt_aliases` maps (`prompt`, `production`) to a version. **Promotion** is `POST /api/prompts/{name}/promote {"version": 2}`, which updates the row and publishes a cache invalidation. The gateway picks it up within 5 s, with no deploy.
- Gateway usage: `{"tomato": {"prompt": "refund-classifier", "variables": {...}}}` renders the promoted version (or `"prompt": "name@2"` to pin).
- **Eval runner**: dataset of ~25 labelled refund tickets. Matrix = prompt versions (v1, v2) × models (groq 70B, gemini flash). Calls go through the gateway with `X-Tomato-Cache: bypass`. Concurrency 2, to respect free quotas. Output per cell: accuracy, mean/p95 latency, ₹ cost. Stored in `eval_results`, shown in the UI as a comparison table, and the best version can be promoted with one click.
- **Shadow traffic (G3)**: if the team policy sets `shadow_model`, sample 10% of requests, replay them in the background to that model (never blocking the client), and store (primary vs shadow output, latency, cost). Report endpoint compares them.

## 10. Reference agent (refund resolution)

- `POST /agent/refund {"ticket": "...", "customer_id": "C1001"}` runs a tool loop (max 6 steps) using its own team key against the gateway (`model: "auto"`).
- Tools on mock DB (Postgres tables `customers`, `orders`, `order_items`, `refunds`):
  - `get_customer_orders`
  - `get_order`
  - `check_refund_eligibility` (delivered ≤ 7 days ago, not already refunded, within category rules)
  - `issue_refund` (auto-approved up to ₹2000)
  - `escalate_to_human`
- Each agent run sends `X-Tomato-Session: <run id>`, so the UI can show the full trace tree of one resolution.
- Returns the decision, the reasoning summary and the list of tool calls.

## 11. Database schema (Postgres)

```sql
create extension if not exists vector;
create extension if not exists pgcrypto;

create table teams (
  id uuid primary key default gen_random_uuid(),
  name text unique not null,
  created_at timestamptz not null default now()
);

create table api_keys (
  id uuid primary key default gen_random_uuid(),
  team_id uuid not null references teams(id) on delete cascade,
  key_prefix text not null,
  key_hash text unique not null,          -- sha256 of full key
  rpm int not null default 60,
  active boolean not null default true,
  created_at timestamptz not null default now()
);

create table team_policies (
  team_id uuid primary key references teams(id) on delete cascade,
  routing_policy text not null default 'cheapest'
    check (routing_policy in ('cheapest','fastest','best_quality')),
  blocked_topics text[] not null default '{}',
  budget_inr numeric(14,4),               -- null = unlimited
  budget_tokens bigint,
  cache_enabled boolean not null default true,
  cache_threshold real not null default 0.95,
  cache_ttl_s int not null default 3600,
  cache_max_temperature real not null default 0.3,
  shadow_model text,
  updated_at timestamptz not null default now()
);

create table models (
  id text primary key,                    -- 'groq/llama-3.3-70b-versatile'
  provider text not null,
  upstream_name text not null,
  price_in_inr_per_mtok numeric(12,4) not null,
  price_out_inr_per_mtok numeric(12,4) not null,
  quality_rank int not null,              -- 1 = best
  supports_tools boolean not null default true,
  context_window int not null,
  enabled boolean not null default true
);

create table usage_ledger (
  request_id uuid primary key,
  team_id uuid not null references teams(id),
  key_id uuid references api_keys(id),
  reserved_inr numeric(14,6) not null,
  reserved_tokens bigint not null,
  actual_inr numeric(14,6),
  actual_tokens bigint,
  status text not null check (status in ('reserved','settled','released')),
  created_at timestamptz not null default now(),
  settled_at timestamptz
);
create index on usage_ledger (team_id, created_at);

create table traces (
  id bigserial primary key,
  request_id uuid unique not null,
  session_id text,
  team_id uuid not null,
  key_id uuid,
  ts timestamptz not null,
  route_policy text,
  requested_model text,
  provider text,
  model text,
  status_code int,
  error_code text,
  tokens_in int,
  tokens_out int,
  cost_inr numeric(14,6),
  latency_ms int,
  ttft_ms int,
  gateway_overhead_ms int,
  cache_status text,                      -- miss | hit-exact | hit-semantic | skip
  fallback_chain jsonb,                   -- [{"provider":"groq","outcome":"429"},...]
  attempts int,
  stream boolean,
  partial boolean default false,
  guardrails jsonb,                       -- {"pii":{"phone":1},"blocked":false,"schema_repair":false}
  prompt_ref text
);
create index on traces (team_id, ts desc);
create index on traces (session_id);
create index on traces (ts desc);

create table cache_entries (
  id bigserial primary key,
  team_id uuid not null references teams(id) on delete cascade,
  scope_hash text not null,
  exact_hash text not null,
  embedding vector(384),
  query_text text not null,               -- redacted
  response jsonb not null,
  hits int not null default 0,
  created_at timestamptz not null default now(),
  expires_at timestamptz not null
);
create index on cache_entries (team_id, scope_hash, exact_hash);
create index on cache_entries using hnsw (embedding vector_cosine_ops);

create table prompts (
  id uuid primary key default gen_random_uuid(),
  name text unique not null,
  description text
);
create table prompt_versions (
  id uuid primary key default gen_random_uuid(),
  prompt_id uuid not null references prompts(id) on delete cascade,
  version int not null,
  messages jsonb not null,                -- chat template with {{vars}}
  variables text[] not null default '{}',
  created_at timestamptz not null default now(),
  unique (prompt_id, version)
);
create table prompt_aliases (
  prompt_id uuid references prompts(id) on delete cascade,
  alias text not null default 'production',
  version int not null,
  updated_at timestamptz not null default now(),
  primary key (prompt_id, alias)
);

create table eval_datasets (
  id uuid primary key default gen_random_uuid(),
  name text unique not null
);
create table eval_items (
  id uuid primary key default gen_random_uuid(),
  dataset_id uuid not null references eval_datasets(id) on delete cascade,
  input_vars jsonb not null,
  expected text not null,
  match_type text not null default 'exact'   -- exact | contains | json_field
);
create table eval_runs (
  id uuid primary key default gen_random_uuid(),
  dataset_id uuid not null references eval_datasets(id),
  prompt_id uuid not null references prompts(id),
  versions int[] not null,
  models text[] not null,
  status text not null default 'queued',     -- queued | running | done | failed
  created_at timestamptz not null default now(),
  finished_at timestamptz
);
create table eval_results (
  id bigserial primary key,
  run_id uuid not null references eval_runs(id) on delete cascade,
  item_id uuid not null references eval_items(id),
  prompt_version int not null,
  model text not null,
  output text,
  correct boolean,
  latency_ms int,
  tokens_in int,
  tokens_out int,
  cost_inr numeric(14,6)
);

create table shadow_results (
  id bigserial primary key,
  request_id uuid not null,
  team_id uuid not null,
  primary_model text, shadow_model text,
  primary_output text, shadow_output text,
  primary_latency_ms int, shadow_latency_ms int,
  primary_cost_inr numeric(14,6), shadow_cost_inr numeric(14,6),
  created_at timestamptz not null default now()
);

-- mock orders DB for the refund agent
create table customers (id text primary key, name text, email text, phone text);
create table orders (
  id text primary key, customer_id text references customers(id),
  status text, total_inr numeric(10,2), placed_at timestamptz, delivered_at timestamptz,
  category text
);
create table order_items (order_id text references orders(id), sku text, name text, qty int, price_inr numeric(10,2));
create table refunds (id bigserial primary key, order_id text references orders(id), amount_inr numeric(10,2), reason text, status text, created_at timestamptz default now());
```

## 12. API contracts

### Gateway (data plane)

`POST /v1/chat/completions`
- Header: `Authorization: Bearer <key>`. Optional: `X-Tomato-Chaos`, `X-Tomato-Cache: bypass`, `X-Tomato-Session`, `X-Tomato-Policy`.
- Body: OpenAI schema (`model`, `messages`, `stream`, `tools`, `tool_choice`, `temperature`, `max_tokens`, `response_format`, `stream_options`) plus an optional `tomato: {prompt, variables}`.
- Response: OpenAI `chat.completion` or `chat.completion.chunk` SSE ending in `data: [DONE]`. Response headers: `X-Tomato-Provider`, `X-Tomato-Model`, `X-Tomato-Cache`, `X-Tomato-Overhead-Ms`, `X-Request-Id`.
- Error body: `{"error": {"message", "type", "code"}}`.

`GET /v1/models` (list of enabled models), `GET /healthz`, `GET /metrics`.

### Test hooks (control plane, only when `TOMATO_EVAL_HOOKS=1`)

- `POST /api/eval/team` with body `{"rpm"?: int, "budget_inr"?: number, "blocked_topics"?: [str]}`. Returns `{"api_key": "tmt_..."}`.
- `GET /api/eval/providers` returns `{"providers": ["groq", "gemini"]}`.

### Control plane (admin token required: `Authorization: Bearer <ADMIN_TOKEN>`)

| Method | Path | Purpose |
|---|---|---|
| GET/POST | `/api/teams` | list / create |
| POST | `/api/teams/{id}/keys` | issue key (plaintext shown once) |
| DELETE | `/api/keys/{id}` | revoke |
| GET/PUT | `/api/teams/{id}/policy` | routing, budgets, cache, blocked topics |
| GET | `/api/models` | price table |
| GET/POST | `/api/prompts`, `/api/prompts/{name}/versions` | registry |
| POST | `/api/prompts/{name}/promote` | alias flip |
| POST | `/api/evals/run` | start matrix run |
| GET | `/api/evals/{id}` | results |
| GET | `/api/traces?team=&session=&limit=` | trace list |
| GET | `/api/dashboard/summary?window=24h` | p50/p95, error rate, spend by team, cache hit rate |
| GET | `/api/shadow/report?team=` | shadow comparison |
| GET | `/admin/*` | HTML UI |

### Refund agent

`POST /agent/refund {"ticket": str, "customer_id": str}` returns `{"decision", "refund_id"?, "summary", "tool_calls": [...], "session_id"}`.

## 13. Repo layout

```
tomato-ai-platform/
├── services/{gateway,control_plane,trace_worker,eval_runner,refund_agent}/
├── shared/{providers,routing,guardrails,caching,budgets,schemas,db}/
├── evals/{datasets,results}/
├── tests/{gateway,routing,budgets,guardrails,caching,integration}/
├── scripts/{seed.py,load_test.py,mock_provider.py}
├── deploy/{Dockerfile,supervisord.conf,Caddyfile}
├── .github/workflows/{ci.yml,keepalive.yml}
├── docker-compose.dev.yml     # postgres + redis only
├── .env.example
├── ARCHITECTURE.md
└── README.md
```

## 14. Running on a 16 GB laptop

- Docker only for Postgres (`pgvector/pgvector:pg16`, mem limit 512 MB) and Redis (128 MB). Set WSL2 `memory=4GB` in `.wslconfig`.
- Python services run natively in one venv, one uvicorn worker each. Expected total: about 1.5-2 GB.
- Only the gateway loads the embedding model.
- Tests run against a local fake OpenAI-compatible provider, not the real APIs.

## 15. Testing plan

pytest + pytest-asyncio + httpx, with a fake provider server (controllable latency, 429/5xx, mid-stream failure).
- Gateway: non-stream, stream, tool calls, both providers, key auth.
- Routing: each policy, `model:auto`, chaos header, 429 fallback, retry, mid-stream failure ends the stream.
- Breaker: opens at the threshold, skips the provider, goes half-open, closes, reopens.
- Budgets: sequential and concurrent (20 parallel vs ₹5) never overspend; usage matches the provider-reported tokens; RPM 429.
- Cache: team isolation, scope isolation (different system prompt), temperature skip, tool skip, PII skip, TTL expiry, number-mismatch guard.
- Guardrails: each PII pattern, Devanagari digits, split-across-chunks, blocked topics, schema repair (success and failure).
- Integration: refund agent end to end against the mock provider.
- Load test: 50 concurrent streams on the mock provider. Report gateway overhead p95 in the README.

## 16. Six-day checklist

**Day 0 (tonight, Dec 21)**
- [ ] Create the public GitHub repo (must be created after Dec 21 12 AM IST) and push this file.
- [ ] Create a Groq API key, plus a Gemini key (you have one).
- [ ] Sign up for Neon (free) and Hugging Face. Make a Docker Space.

**Day 1 (Dec 22): Gateway + providers + hooks**
- [ ] Repo scaffold, dev compose, config, DB migrations, seed models.
- [ ] Provider adapter interface. Groq, Gemini, mock adapters. Normalize streaming tool-call deltas.
- [ ] `/v1/chat/completions` (stream, tools, usage), API keys.
- [ ] Control plane: `/api/eval/team`, `/api/eval/providers` behind `TOMATO_EVAL_HOOKS`.
- Exit: a curl with the OpenAI SDK works against both providers, streaming and tools.

**Day 2 (Dec 23): Routing + resilience**
- [ ] Policies, `auto`, capability filter, fallback, retries, backoff, timeouts.
- [ ] Breaker with the Redis state machine. Chaos header.
- [ ] Mid-stream failure handling. Fake-provider tests.
- Exit: the chaos header on either provider still succeeds. Breaker test green.

**Day 3 (Dec 24): Budgets + guardrails**
- [ ] RPM limiter, atomic reserve/reconcile, ledger, 429 errors.
- [ ] PII redaction (in, out, split chunks), Devanagari digits, blocked topics, schema repair.
- Exit: concurrency budget test and PII tests green.

**Day 4 (Dec 25): Cache + traces + dashboard**
- [ ] Embedder, exact + semantic cache, safety rules, hit-rate metrics.
- [ ] Trace queue, Redis stream publisher, worker with consumer group and DLQ.
- [ ] Dashboard endpoints and page (p50/p95, errors, spend by team, cache).
- Exit: traces appear without blocking, and cache isolation tests are green.

**Day 5 (Dec 26): Prompts + evals + agent**
- [ ] Registry, versions, promotion, gateway resolve.
- [ ] Eval dataset (25 items), runner, comparison UI, real results saved to `evals/results/`.
- [ ] Refund agent and its tools. Seed the mock DB. Trace view by session.
- Exit: the agent resolves 3 demo tickets end to end.

**Day 6 (Dec 27, submit before evening)**
- [ ] Deploy to the Space. Keep-alive workflow. Smoke test the public URL with the hooks.
- [ ] Load test numbers, README, diagram, screenshots, tests in CI.
- [ ] Fill the 3-line description and submit. Links lock on submit, so test first.
- Stretch only if everything above is done: shadow traffic, MCP server, A/B routing.

## 17. Walkthrough answers (prepare these)

- **Where does the hot path end?** At the last SSE byte flushed to the client. Reconciliation, cache writes, traces and breaker updates happen after, off the client's clock.
- **How does the breaker open and close?** Section 4: 5 failures in 30 s opens it, a 20 s cooldown goes half-open, one probe decides.
- **How do you stop wrong cached answers?** Team isolation, a scope hash over prompt/tools/system/format, high threshold, exact matching on prior turns, skip rules for tools, temperature and PII, a number-mismatch guard, and a TTL.
- **What breaks first at 10x?** In order: free-tier provider quotas, then the single event loop's CPU (embedding and redaction), then trace insert throughput and Redis memory. Fixes: more gateway replicas with the semantic search moved to pgvector or Qdrant, batched inserts or ClickHouse, paid provider tiers, per-team provider quotas.

## 18. Known risks

- Free provider quotas may change or throttle. Mitigation: aggressive caching, a small eval set, a mock provider for load tests, and an OpenRouter spare.
- Neon cold starts add about 1 s to the first query after idle. The hot path avoids Postgres on purpose.
- Free hosting policies may change. Verify at signup, and keep a Render fallback (with Gemini embeddings instead of fastembed because of its 512 MB RAM limit).
- The blocked-topic embedding threshold needs tuning on real examples (Day 3).