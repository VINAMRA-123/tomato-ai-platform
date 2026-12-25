-- Day 1 schema: tenancy, API keys, per-team policy.
-- Later milestones add their tables in new numbered files (never edit applied ones).

create table if not exists teams (
  id uuid primary key default gen_random_uuid(),
  name text unique not null,
  created_at timestamptz not null default now()
);

create table if not exists api_keys (
  id uuid primary key default gen_random_uuid(),
  team_id uuid not null references teams(id) on delete cascade,
  key_prefix text not null,
  key_hash text unique not null,
  rpm int not null default 60 check (rpm > 0),
  active boolean not null default true,
  created_at timestamptz not null default now()
);
create index if not exists api_keys_team_idx on api_keys (team_id);

create table if not exists team_policies (
  team_id uuid primary key references teams(id) on delete cascade,
  routing_policy text not null default 'cheapest'
    check (routing_policy in ('cheapest','fastest','best_quality')),
  blocked_topics text[] not null default '{}',
  budget_inr numeric(14,4),
  budget_tokens bigint,
  cache_enabled boolean not null default true,
  cache_threshold real not null default 0.95,
  cache_ttl_s int not null default 3600,
  updated_at timestamptz not null default now()
);
