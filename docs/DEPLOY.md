# Deploying on Render (free, no card)

Why this combination: Render's free web service needs no credit card, the free Key Value
instance gives a real Redis-compatible store (Lua scripts and streams, which the gateway
uses) with no per-command quota, and the database stays on Neon, which already works.

## What you click (about 15 minutes)

1. Push this repo to GitHub (already public). Make sure `render.yaml` is on `main`.
2. render.com -> sign up with GitHub (no card asked for free services).
3. New -> **Blueprint** -> pick the repo. Render reads `render.yaml` and shows two resources:
   `tomato-ai-platform` (web, free) and `tomato-kv` (Key Value, free).
4. It asks for the four `sync: false` values. Paste:
   - `DATABASE_URL`: the same Neon URL as your local `.env`
   - `GROQ_API_KEY`, `GEMINI_API_KEY`: the same keys
   - `DASHBOARD_TOKEN`: a long random string you make up (protects /dashboard)
5. Apply. First build takes a few minutes. When it is live you get `https://tomato-ai-platform-xxxx.onrender.com`.

If Render rejects the blueprint, create the two resources by hand in the dashboard with the
same settings (build `pip install -r requirements.txt`, start
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`, Key Value free with `allkeys-lru`,
then set `REDIS_URL` to the Key Value's *internal* URL) and add the env vars from the file.

## Smoke test the live URL (Git Bash)

```bash
BASE=https://tomato-ai-platform-xxxx.onrender.com
curl -s $BASE/health
curl -s $BASE/health/ready                      # both checks should be true
KEY=$(curl -s -X POST $BASE/api/eval/team -H 'content-type: application/json' -d '{}' | python -c 'import sys,json;print(json.load(sys.stdin)["api_key"])')
curl -s $BASE/v1/chat/completions -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Say hi in 3 words"}]}'
curl -s $BASE/api/eval/providers
```

## Keeping it awake until 31 Jan (important)

A free web service sleeps after 15 minutes without traffic and needs about a minute to wake.
An evaluator's first request would hit that cold start. Fix: an external pinger.

- cron-job.org (free, no card): create a job, URL `<BASE>/health`, every 10 minutes.
- Or UptimeRobot (free): HTTP monitor on `<BASE>/health`, 5-minute interval.

`/health` does not touch Postgres or Redis, so pinging it does not wake Neon or burn quota.
Render gives 750 free instance hours per month; one always-on service uses about 744, so keep
this as the **only** free web service in the workspace.

## Known limits (be honest about these in the README)

- Free Key Value is in-memory only. A restart loses rate-limit windows, trace backlog and the
  hot cache index. The design tolerates it: budgets rebuild from the Postgres ledger, cache
  entries reload from Postgres at startup, traces are best-effort.
- 512 MB RAM / 0.1 CPU: the local embedding model is disabled here (`EMBEDDER=hash`, lexical
  similarity only). The real model works locally.
- Render may suspend a free service that makes "unusually high" outbound traffic. Our outbound
  calls are small JSON requests to Neon, Groq and Gemini.
- Anyone who knows the URL can create teams (the competition requires `/api/eval/team`). Cap
  the damage with a default budget per hook-created team (see README, "Abuse limits").
