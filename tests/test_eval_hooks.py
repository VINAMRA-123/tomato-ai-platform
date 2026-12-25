import pytest
from sqlalchemy import text

from app.core.database import get_database_engine
from tests.conftest import running_app


async def test_team_creation_without_body_returns_working_key(client):
    resp = await client.post("/api/eval/team")
    assert resp.status_code == 200
    key = resp.json()["api_key"]
    assert key.startswith("tmt_") and set(resp.json()) == {"api_key"}

    models = await client.get("/v1/models", headers={"Authorization": f"Bearer {key}"})
    assert models.status_code == 200


async def test_options_are_stored_and_key_is_hashed(client):
    resp = await client.post(
        "/api/eval/team", json={"rpm": 7, "budget_inr": 12.5, "blocked_topics": ["politics", "weapons"]}
    )
    key = resp.json()["api_key"]
    async with get_database_engine().connect() as conn:
        row = (await conn.execute(text(
            "select k.rpm, k.key_hash, k.key_prefix, p.budget_inr, p.blocked_topics, p.routing_policy "
            "from api_keys k join team_policies p on p.team_id = k.team_id"))).mappings().one()
    assert row["rpm"] == 7 and float(row["budget_inr"]) == 12.5
    assert row["blocked_topics"] == ["politics", "weapons"] and row["routing_policy"] == "cheapest"
    assert key not in row["key_hash"] and row["key_hash"] != key and len(row["key_hash"]) == 64
    assert key.startswith(row["key_prefix"])


async def test_each_call_creates_a_distinct_team_and_key(client):
    a = (await client.post("/api/eval/team", json={})).json()["api_key"]
    b = (await client.post("/api/eval/team", json={})).json()["api_key"]
    assert a != b
    async with get_database_engine().connect() as conn:
        assert (await conn.execute(text("select count(*) from teams"))).scalar_one() == 2


@pytest.mark.parametrize("body", [{"rpm": 0}, {"rpm": "x"}, {"budget_inr": -1}, {"blocked_topics": "no"}])
async def test_invalid_options_are_rejected(client, body):
    resp = await client.post("/api/eval/team", json=body)
    assert resp.status_code == 400 and resp.json()["error"]["code"] == "invalid_request"


async def test_providers_lists_only_real_providers(client):
    resp = await client.get("/api/eval/providers")
    assert resp.status_code == 200
    assert resp.json() == {"providers": ["groq", "gemini"]}  # the hidden mock is excluded


async def test_hooks_are_404_when_flag_is_off(monkeypatch):
    async with running_app(monkeypatch, TOMATO_EVAL_HOOKS="0") as c:
        assert (await c.post("/api/eval/team", json={})).status_code == 404
        assert (await c.get("/api/eval/providers")).status_code == 404


async def test_hook_teams_get_default_and_clamped_caps(client, monkeypatch):
    from app.core.config import get_settings

    st = get_settings()
    monkeypatch.setattr(st, "eval_team_default_rpm", 30)
    monkeypatch.setattr(st, "eval_team_default_budget_inr", 5.0)
    monkeypatch.setattr(st, "eval_team_max_rpm", 100)
    monkeypatch.setattr(st, "eval_team_max_budget_inr", 50.0)
    await client.post("/api/eval/team", json={})  # defaults
    await client.post("/api/eval/team", json={"rpm": 10_000, "budget_inr": 9999})  # clamped
    await client.post("/api/eval/team", json={"rpm": 7, "budget_inr": 12.5})  # within caps
    async with get_database_engine().connect() as conn:
        rows = (await conn.execute(text(
            "select k.rpm, p.budget_inr from api_keys k join team_policies p on p.team_id = k.team_id "
            "order by k.created_at"))).all()
    got = [(r[0], float(r[1])) for r in rows]
    assert got == [(30, 5.0), (100, 50.0), (7, 12.5)]
