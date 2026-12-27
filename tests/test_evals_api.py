import asyncio

import httpx
import pytest
from sqlalchemy import text

from app.core.database import get_database_engine
from app.evals import runner
from app.evals.dataset import ticket_triage
from tests.conftest import running_app
from tests.helpers import Slow, Upstream, completion_body, gemini_id, groq_id, install

EXPECTED = {i.input: i.expected for i in ticket_triage()}


def classifier(wrong_for=None):
    """Fake model: v1 (loose prompt) answers in a sentence; v2 (strict prompt) answers with the bare label.
    `wrong_for` lists labels this model gets wrong."""

    def handle(body):
        system, ticket = body["messages"][0]["content"], body["messages"][1]["content"]
        label = EXPECTED[ticket]
        if wrong_for and label in wrong_for:
            label = "billing" if label != "billing" else "refund"
        out = label if "ONLY" in system else f"I think this is a {label} issue."
        return httpx.Response(200, json=completion_body(out, body["model"]))

    return handle


async def team(client, **body):
    body.setdefault("rpm", 100000)
    resp = await client.post("/api/eval/team", json=body)
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}


async def wait(client, h, run_id, timeout=30):
    for _ in range(int(timeout / 0.1)):
        run = (await client.get(f"/v1/evals/{run_id}", headers=h)).json()
        if run["status"] != "running":
            return run
        await asyncio.sleep(0.1)
    raise AssertionError("eval did not finish")


async def start(client, h, **kw):
    body = {"prompt": "ticket-triage", "versions": [1, 2], "models": [groq_id(), gemini_id()], **kw}
    return await client.post("/v1/evals/run", json=body, headers=h)


async def test_full_run_compares_versions_and_models_with_exact_numbers(client):
    install(client, Upstream(handler=classifier()), Upstream(handler=classifier(wrong_for=["other"])))
    h = await team(client)
    assert (await client.post("/v1/evals/demo-setup", headers=h)).json()["versions"] == [1, 2]
    assert (await client.post("/v1/evals/demo-setup", headers=h)).json()["created"] is False  # idempotent
    started = await start(client, h)
    assert started.status_code == 202 and started.json()["total_calls"] == 100
    run = await wait(client, h, started.json()["id"])
    assert run["status"] == "done" and run["progress"] == {"done": 100, "total": 100}
    rows = {(r["version"], r["model"]): r for r in run["results"]["rows"]}
    assert len(rows) == 4 and all(r["n"] == 25 and r["errors"] == 0 and r["fallbacks"] == 0 for r in rows.values())
    assert rows[(1, groq_id())]["exact_accuracy"] == 0.0 and rows[(1, groq_id())]["lenient_accuracy"] == 1.0  # right but chatty
    assert rows[(2, groq_id())]["exact_accuracy"] == 1.0
    assert rows[(2, gemini_id())]["exact_accuracy"] == 0.8  # gets the 5 'other' tickets wrong
    assert rows[(2, groq_id())]["tokens"] == 25 * 6 and rows[(2, groq_id())]["cost_inr"] > 0
    assert run["results"]["winner"] == {"version": 2, "model": groq_id(), "exact_accuracy": 1.0, "tie": False}
    assert run["results"]["exact_accuracy_by_version"] == {"1": 0.0, "2": 0.9}
    failures = run["results"]["failures"]
    assert len(failures) == 15 and {(f["version"], f["model"]) for f in failures} == set(rows) - {(2, groq_id())}  # 5 examples per failing column
    assert all(f["output"] for f in failures)


async def test_eval_calls_go_through_the_gateway_ledger_and_traces(client):
    install(client, Upstream(handler=classifier()), Upstream(handler=classifier()))
    h = await team(client)
    await client.post("/v1/evals/demo-setup", headers=h)
    run = await wait(client, h, (await start(client, h, models=[groq_id()], versions=[2], limit=5)).json()["id"])
    assert run["status"] == "done"
    from tests.helpers import ledger_rows, trace_rows

    assert len(await ledger_rows()) == 5 and len(await trace_rows(client)) == 5


async def test_the_cache_never_answers_eval_calls(monkeypatch):
    async with running_app(monkeypatch, CACHE_ENABLED="1") as client:
        groq = Upstream(handler=classifier())
        install(client, groq, Upstream(handler=classifier()))
        h = await team(client)
        await client.post("/v1/evals/demo-setup", headers=h)
        for _ in range(2):
            run = await wait(client, h, (await start(client, h, models=[groq_id()], versions=[2], limit=5)).json()["id"])
            assert run["status"] == "done"
        assert len(groq.requests) == 10  # the second run really called the model again


async def test_fallbacks_are_counted_not_hidden(client):
    install(client, Upstream(status=500), Upstream(handler=classifier()))
    h = await team(client)
    await client.post("/v1/evals/demo-setup", headers=h)
    run = await wait(client, h, (await start(client, h, models=[groq_id()], versions=[2], limit=5)).json()["id"])
    (row,) = run["results"]["rows"]
    assert row["fallbacks"] == 5 and row["exact_accuracy"] == 1.0 and row["model"] == groq_id()


async def test_budget_exhaustion_counts_as_errors_not_as_passing(client):
    install(client, Upstream(handler=classifier()), Upstream(handler=classifier()))
    h = await team(client, budget_inr=0)
    await client.post("/v1/evals/demo-setup", headers=h)
    run = await wait(client, h, (await start(client, h, models=[groq_id()], versions=[2], limit=5)).json()["id"])
    (row,) = run["results"]["rows"]
    assert (row["n"], row["errors"], row["exact_accuracy"]) == (5, 5, 0.0)
    assert {f["error"] for f in run["results"]["failures"]} == {"budget_exceeded"}


async def test_inline_items_and_custom_labels(client):
    def yes_no(body):
        return httpx.Response(200, json=completion_body("yes" if "good" in body["messages"][0]["content"] else "no", body["model"]))

    install(client, Upstream(handler=yes_no), Upstream(handler=yes_no))
    h = await team(client)
    await client.post("/v1/prompts", json={"name": "senti", "messages": [{"role": "user", "content": "{{ticket}}"}]}, headers=h)
    items = [{"input": "good stuff", "expected": "Yes"}, {"input": "bad stuff", "expected": "no"}, {"input": "good-ish", "expected": "no"}]
    run = await wait(client, h, (await client.post("/v1/evals/run", json={"prompt": "senti", "versions": [1], "models": [groq_id()], "items": items}, headers=h)).json()["id"])
    assert run["config"]["labels"] == ["no", "yes"] and run["results"]["rows"][0]["exact_accuracy"] == round(2 / 3, 4)


async def test_request_validation(client):
    install(client, Upstream(handler=classifier()), Upstream(handler=classifier()))
    h = await team(client)
    await client.post("/v1/evals/demo-setup", headers=h)
    await client.post("/v1/prompts", json={"name": "two-vars", "messages": [{"role": "user", "content": "{{ticket}} {{other}}"}]}, headers=h)

    async def code(resp):
        return resp.status_code, resp.json()["error"]["code"]

    assert await code(await start(client, h, models=["gpt-4o"])) == (400, "unknown_model")
    assert await code(await start(client, h, models=["auto"])) == (400, "unknown_model")
    assert await code(await start(client, h, models=[groq_id(), groq_id()])) == (400, "invalid_eval")
    assert await code(await start(client, h, versions=[1, 1])) == (400, "invalid_eval")
    assert await code(await start(client, h, versions=[7])) == (404, "prompt_not_found")
    assert await code(await start(client, h, dataset="nope")) == (400, "unknown_dataset")
    assert await code(await start(client, h, limit=0)) == (400, "invalid_eval")
    assert await code(await start(client, h, prompt="two-vars", versions=[1])) == (400, "invalid_eval")
    assert await code(await start(client, h, prompt="missing")) == (404, "prompt_not_found")
    assert (await client.post("/v1/evals/run", json={}, headers=h)).status_code == 400
    assert (await client.post("/v1/evals/run", json={})).status_code == 401


async def test_one_running_eval_per_team_and_runs_are_private(client):
    install(client, Slow(delay=0.4, handler=classifier()), Slow(delay=0.4, handler=classifier()))
    a, b = await team(client), await team(client)
    await client.post("/v1/evals/demo-setup", headers=a)
    first = (await start(client, a, models=[groq_id()], versions=[2], limit=2)).json()["id"]
    second = await start(client, a, models=[groq_id()], versions=[2], limit=2)
    assert second.status_code == 409 and second.json()["error"]["code"] == "eval_already_running"
    assert (await client.get(f"/v1/evals/{first}", headers=b)).status_code == 404  # other team cannot read it
    assert (await client.get("/v1/evals/not-a-uuid", headers=a)).status_code == 404
    assert (await client.get("/v1/evals", headers=b)).json() == {"runs": []}
    assert [r["id"] for r in (await client.get("/v1/evals", headers=a)).json()["runs"]] == [first]
    await wait(client, a, first)
    assert (await start(client, a, models=[groq_id()], versions=[2], limit=2)).status_code == 202  # allowed once finished
    await wait(client, a, (await client.get("/v1/evals", headers=a)).json()["runs"][0]["id"])


async def test_shutdown_and_restart_never_leave_a_run_stuck_running(client):
    install(client, Slow(delay=5, handler=classifier()), Slow(delay=5, handler=classifier()))
    h = await team(client)
    await client.post("/v1/evals/demo-setup", headers=h)
    run_id = (await start(client, h, models=[groq_id()], versions=[2], limit=3)).json()["id"]
    await asyncio.sleep(0.2)
    await runner.cancel_all()
    run = (await client.get(f"/v1/evals/{run_id}", headers=h)).json()
    assert run["status"] == "failed" and "interrupted" in run["error"]
    # a run orphaned by a crash (no task, still 'running') is failed at the next startup
    async with get_database_engine().begin() as conn:
        await conn.execute(text("update eval_runs set status = 'running', error = null"))
    assert await runner.fail_interrupted() == 1
    assert (await client.get(f"/v1/evals/{run_id}", headers=h)).json()["error"] == "interrupted by restart"
