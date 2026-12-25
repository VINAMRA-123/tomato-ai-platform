-- Day 3: one row per gateway request that reached (or tried to reach) a provider.
-- This is the durable source of truth for spend. Redis holds fast counters that can
-- always be rebuilt from here (see app/services/budget.py).
--   settled  = tokens were consumed; amounts are the provider-reported usage
--   released = the request failed before consuming anything; amounts are zero
-- Cost is stored as integer micro-rupees (1 INR = 1,000,000) so sums never drift.

create table if not exists usage_ledger (
  request_id text primary key,
  team_id uuid not null references teams(id) on delete cascade,
  key_id uuid,
  provider text,
  model text,
  prompt_tokens int not null default 0,
  completion_tokens int not null default 0,
  total_tokens int not null default 0,
  cost_micro_inr bigint not null default 0,
  status text not null check (status in ('settled','released')),
  cache_hit boolean not null default false,
  created_at timestamptz not null default now()
);
create index if not exists usage_ledger_team_time_idx on usage_ledger (team_id, created_at);
