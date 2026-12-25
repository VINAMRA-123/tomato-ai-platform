-- Day 5: prompt registry, eval runs and the refund agent's mock order database.

-- A prompt is a named, per-team template. Its versions are IMMUTABLE; "promote" only
-- moves the active pointer, so changing what production uses is one UPDATE (and rolling
-- back is promoting an older version), with no deploy.
create table if not exists prompts (
  id uuid primary key default gen_random_uuid(),
  team_id uuid not null references teams(id) on delete cascade,
  name text not null,
  active_version int,
  created_at timestamptz not null default now(),
  unique (team_id, name)
);

create table if not exists prompt_versions (
  prompt_id uuid not null references prompts(id) on delete cascade,
  version int not null check (version > 0),
  messages jsonb not null,            -- [{"role": ..., "content": "... {{var}} ..."}]
  variables text[] not null default '{}',
  note text,
  created_at timestamptz not null default now(),
  primary key (prompt_id, version)
);

-- Versions can be inserted but never edited, even by a buggy code path.
create or replace function prompt_versions_are_immutable() returns trigger as $$
begin
  raise exception 'prompt versions are immutable';
end;
$$ language plpgsql;

drop trigger if exists prompt_versions_no_update on prompt_versions;
create trigger prompt_versions_no_update before update on prompt_versions
  for each row execute function prompt_versions_are_immutable();

-- Audit trail of who pointed production at what, and when.
create table if not exists prompt_events (
  id bigserial primary key,
  prompt_id uuid not null references prompts(id) on delete cascade,
  action text not null check (action in ('create','promote')),
  version int not null,
  previous_version int,
  created_at timestamptz not null default now()
);
create index if not exists prompt_events_prompt_idx on prompt_events (prompt_id, id);

create table if not exists eval_runs (
  id uuid primary key default gen_random_uuid(),
  team_id uuid not null references teams(id) on delete cascade,
  prompt_name text not null,
  status text not null check (status in ('running','done','failed')),
  config jsonb not null,
  progress jsonb not null default '{"done":0,"total":0}',
  results jsonb,
  error text,
  created_at timestamptz not null default now(),
  finished_at timestamptz
);
create index if not exists eval_runs_team_idx on eval_runs (team_id, created_at desc);

-- Refund agent: a small mock order system, scoped per team so teams never see each other's data.
create table if not exists orders (
  team_id uuid not null references teams(id) on delete cascade,
  order_id text not null,
  customer_id text not null,
  item text not null,
  amount_inr numeric(12,2) not null check (amount_inr > 0),
  status text not null check (status in ('placed','shipped','delivered','cancelled')),
  delivered_at timestamptz,
  created_at timestamptz not null default now(),
  primary key (team_id, order_id)
);

-- At most ONE refund record per order: the primary key is what makes refunds idempotent
-- and race-free, no matter how many times (or how concurrently) the model asks.
create table if not exists refunds (
  team_id uuid not null,
  order_id text not null,
  amount_inr numeric(12,2) not null,
  reason text not null,
  status text not null check (status in ('issued','escalated')),
  created_at timestamptz not null default now(),
  primary key (team_id, order_id),
  foreign key (team_id, order_id) references orders(team_id, order_id) on delete cascade
);
