-- Day 4: semantic cache storage and request traces.

-- Durable copy of the semantic cache. The hot path reads an in-memory index; this table
-- lets a restarted gateway warm that index again. Only REDACTED text is ever stored.
create table if not exists cache_entries (
  id uuid primary key default gen_random_uuid(),
  team_id uuid not null references teams(id) on delete cascade,
  scope text not null,          -- hash of everything except the last user message
  embedder text not null,       -- vectors from different embedders are never compared
  text_hash text not null,      -- hash of the normalised last user message (exact-hit path)
  query_text text not null,     -- redacted last user message (used to rebuild guards)
  embedding bytea not null,     -- float32, L2-normalised
  response jsonb not null,
  model_id text,
  created_at timestamptz not null default now(),
  expires_at timestamptz not null
);
create index if not exists cache_entries_team_scope_idx on cache_entries (team_id, scope);
create index if not exists cache_entries_expiry_idx on cache_entries (expires_at);

-- One row per request after authentication: metadata only, never prompt or reply text.
create table if not exists traces (
  request_id text primary key,
  ts timestamptz not null default now(),
  team_id uuid not null references teams(id) on delete cascade,
  key_id uuid,
  status int not null,
  error_code text,
  provider text,
  model text,
  stream boolean not null default false,
  latency_ms int not null,
  ttfb_ms int,
  overhead_ms real,             -- latency spent in the gateway, not waiting for providers
  prompt_tokens int not null default 0,
  completion_tokens int not null default 0,
  cost_micro_inr bigint not null default 0,
  cache text not null default 'off',   -- hit | miss | bypass | off
  attempts int not null default 0,
  schema_repair boolean not null default false,
  pii_redacted int not null default 0
);
create index if not exists traces_ts_idx on traces (ts);
create index if not exists traces_team_ts_idx on traces (team_id, ts);
