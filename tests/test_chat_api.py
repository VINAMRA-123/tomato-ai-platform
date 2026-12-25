import json

import httpx
import pytest

from app.services.teams import create_team_with_key
from tests.conftest import parse_sse, running_app
from tests.helpers import USER, Upstream, install


# ------------------------------------------------------------------- mock basics
async def test_non_streaming_response_shape(client, auth):
    resp = await client.post("/v1/chat/completions", json={"model": "mock/echo", "messages": USER}, headers=auth)
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion" and data["model"] == "mock/echo"
    assert data["choices"][0]["message"] == {"role": "assistant", "content": "mock reply: hello there"}
    assert data["usage"]["total_tokens"] > 0
    assert resp.headers["x-tomato-provider"] == "mock" and resp.headers["x-request-id"].startswith("req_")


async def test_streaming_sse_format(client, auth):
    resp = await client.post(
        "/v1/chat/completions", json={"model": "mock/echo", "messages": USER, "stream": True}, headers=auth
    )
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "mock reply: hello there"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert not any(c.get("usage") for c in chunks)  # not requested -> not sent
    assert len({c["id"] for c in chunks}) == 1


async def test_stream_usage_only_when_requested(client, auth):
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "mock/echo", "messages": USER, "stream": True, "stream_options": {"include_usage": True}},
        headers=auth,
    )
    last = parse_sse(resp.text)[-2]
    assert last["choices"] == [] and last["usage"]["total_tokens"] > 0


TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
TOOL_MSG = [{"role": "user", "content": "weather? tool:get_weather"}]


async def test_tool_call_non_streaming(client, auth):
    resp = await client.post(
        "/v1/chat/completions", json={"model": "mock/echo", "messages": TOOL_MSG, "tools": TOOLS}, headers=auth
    )
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_weather" and json.loads(call["function"]["arguments"]) == {"city": "Pune"}


async def test_tool_call_streaming_fragments_reassemble(client, auth):
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "mock/echo", "messages": TOOL_MSG, "tools": TOOLS, "stream": True},
        headers=auth,
    )
    chunks = parse_sse(resp.text)[:-1]
    args, names = "", []
    for c in chunks:
        for tc in c["choices"][0]["delta"].get("tool_calls", []):
            names.append(tc["function"].get("name"))
            args += tc["function"]["arguments"]
    assert [n for n in names if n] == ["get_weather"] and json.loads(args) == {"city": "Pune"}
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


# ------------------------------------------------------- real adapters, fake HTTP
async def test_auto_routes_by_team_policy_default_cheapest(client, auth):
    groq, gemini = Upstream("from groq"), Upstream("from gemini")
    install(client, groq, gemini)
    for model in ("auto", "gpt-4o", "some-unknown-model"):
        resp = await client.post("/v1/chat/completions", json={"model": model, "messages": USER}, headers=auth)
        assert resp.status_code == 200 and resp.json()["choices"][0]["message"]["content"] == "from groq"
        assert resp.headers["x-tomato-provider"] == "groq"
    assert not gemini.requests


async def test_best_quality_policy_routes_to_gemini(client):
    _, key = await create_team_with_key(routing_policy="best_quality")
    groq, gemini = Upstream("from groq"), Upstream("from gemini")
    install(client, groq, gemini)
    resp = await client.post(
        "/v1/chat/completions", json={"model": "auto", "messages": USER}, headers={"Authorization": f"Bearer {key}"}
    )
    assert resp.json()["choices"][0]["message"]["content"] == "from gemini"
    assert resp.json()["model"] == "gemini/gemini-3.5-flash-lite"


async def test_request_is_forwarded_upstream_correctly(client, auth):
    groq, gemini = Upstream(), Upstream()
    install(client, groq, gemini)
    await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": USER, "tools": TOOLS, "temperature": 0.2, "top_p": 0.9, "tomato": {"x": 1}},
        headers=auth,
    )
    sent = groq.requests[0]
    assert sent["model"] == "openai/gpt-oss-120b"  # upstream name, not "auto"
    assert sent["max_tokens"] == 1024 and sent["tools"] == TOOLS and sent["temperature"] == 0.2
    assert sent["top_p"] == 0.9  # unknown OpenAI params pass through
    assert "tomato" not in sent and sent["stream"] is False


async def test_streaming_through_real_adapter(client, auth):
    groq, gemini = Upstream("streamed text"), Upstream()
    install(client, groq, gemini)
    resp = await client.post(
        "/v1/chat/completions", json={"model": "auto", "messages": USER, "stream": True}, headers=auth
    )
    chunks = parse_sse(resp.text)[:-1]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == "streamed text"
    assert groq.requests[0]["stream"] is True and groq.requests[0]["stream_options"] == {"include_usage": True}
    assert chunks[0]["model"] == "groq/openai/gpt-oss-120b"


async def test_gemini_tool_stream_is_openai_compatible_for_clients(client):
    _, key = await create_team_with_key(routing_policy="best_quality")

    def gemini_handler(body):  # indexless, id-less tool call + finish_reason "stop"
        events = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
                {"function": {"name": "get_weather", "arguments": '{"city":"Pune"}'}}]}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        content = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx.Response(200, content=content.encode())

    install(client, Upstream(), Upstream(handler=gemini_handler))
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": USER, "tools": TOOLS, "stream": True},
        headers={"Authorization": f"Bearer {key}"},
    )
    chunks = parse_sse(resp.text)[:-1]
    call = chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert call["index"] == 0 and call["id"].startswith("call_") and call["type"] == "function"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


# -------------------------------------------------------------- fallback + chaos
@pytest.mark.parametrize("status, groq_calls", [(429, 1), (401, 1), (500, 2), (503, 2)])
async def test_non_streaming_falls_back_when_first_provider_fails(client, auth, status, groq_calls):
    # 429/401: move on immediately. 5xx: retry the same provider once, then fall back.
    groq, gemini = Upstream(status=status), Upstream("saved by gemini")
    install(client, groq, gemini)
    resp = await client.post("/v1/chat/completions", json={"model": "auto", "messages": USER}, headers=auth)
    assert resp.status_code == 200 and resp.json()["choices"][0]["message"]["content"] == "saved by gemini"
    assert resp.headers["x-tomato-provider"] == "gemini" and len(groq.requests) == groq_calls
    assert resp.headers["x-tomato-attempts"] == str(groq_calls + 1)


async def test_streaming_falls_back_before_first_chunk(client, auth):
    install(client, Upstream(status=500), Upstream("gemini stream"))
    resp = await client.post(
        "/v1/chat/completions", json={"model": "auto", "messages": USER, "stream": True}, headers=auth
    )
    assert resp.status_code == 200 and resp.headers["x-tomato-provider"] == "gemini"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in parse_sse(resp.text)[:-1] if c["choices"])
    assert text == "gemini stream"


async def test_timeout_falls_back(client, auth):
    def slow(body):
        raise httpx.ReadTimeout("slow")

    install(client, Upstream(handler=slow), Upstream("fast"))
    resp = await client.post("/v1/chat/completions", json={"model": "auto", "messages": USER}, headers=auth)
    assert resp.status_code == 200 and resp.headers["x-tomato-provider"] == "gemini"


@pytest.mark.parametrize("failing, expected", [("groq", "gemini"), ("gemini", "groq")])
@pytest.mark.parametrize("stream", [False, True])
async def test_chaos_header_forces_fallback(client, auth, failing, expected, stream):
    groq, gemini = Upstream("g"), Upstream("m")
    install(client, groq, gemini)
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": USER, "stream": stream},
        headers={**auth, "X-Tomato-Chaos": f"fail-provider={failing}"},
    )
    assert resp.status_code == 200 and resp.headers["x-tomato-provider"] == expected
    skipped = groq if failing == "groq" else gemini
    assert skipped.requests == []  # treated as failing without calling it


async def test_chaos_unknown_provider_name_is_ignored(client, auth):
    install(client, Upstream(), Upstream())
    resp = await client.post(
        "/v1/chat/completions", json={"model": "auto", "messages": USER},
        headers={**auth, "X-Tomato-Chaos": "fail-provider=nonexistent"},
    )
    assert resp.status_code == 200 and resp.headers["x-tomato-provider"] == "groq"


async def test_chaos_header_ignored_when_hooks_disabled(monkeypatch):
    async with running_app(monkeypatch, TOMATO_EVAL_HOOKS="0") as c:
        _, key = await create_team_with_key()
        groq, gemini = Upstream("g"), Upstream("m")
        install(c, groq, gemini)
        resp = await c.post(
            "/v1/chat/completions", json={"model": "auto", "messages": USER},
            headers={"Authorization": f"Bearer {key}", "X-Tomato-Chaos": "fail-provider=groq"},
        )
        assert resp.headers["x-tomato-provider"] == "groq"


async def test_all_providers_failing_returns_503_with_chain(client, auth):
    install(client, Upstream(status=500), Upstream(status=503))
    resp = await client.post("/v1/chat/completions", json={"model": "auto", "messages": USER}, headers=auth)
    err = resp.json()["error"]
    assert resp.status_code == 503 and err["code"] == "all_providers_failed"
    assert "groq=500" in err["message"] and "gemini=503" in err["message"]


async def test_all_providers_rate_limited_returns_429_with_retry_after(client, auth):
    install(client, Upstream(status=429, headers={"retry-after": "9"}), Upstream(status=429))
    resp = await client.post("/v1/chat/completions", json={"model": "auto", "messages": USER}, headers=auth)
    assert resp.status_code == 429 and resp.json()["error"]["code"] == "provider_rate_limited"
    assert resp.headers["retry-after"] == "9"


async def test_upstream_400_is_not_retried_elsewhere(client, auth):
    groq, gemini = Upstream(status=400), Upstream("never")
    install(client, groq, gemini)
    resp = await client.post("/v1/chat/completions", json={"model": "auto", "messages": USER}, headers=auth)
    assert resp.status_code == 400 and resp.json()["error"]["code"] == "upstream_rejected_request"
    assert gemini.requests == []


async def test_midstream_failure_ends_with_error_event_not_a_provider_switch(client, auth):
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "mock/echo", "messages": [{"role": "user", "content": "MOCK_MIDSTREAM_FAIL"}], "stream": True},
        headers=auth,
    )
    assert resp.status_code == 200
    events = parse_sse(resp.text)
    assert events[-1] == "[DONE]" and events[-2]["error"]["code"] == "provider_stream_error"
    assert any(isinstance(e, dict) and "choices" in e for e in events[:-2])  # got partial data first


# -------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "body",
    [
        {"model": "auto", "messages": []},
        {"model": "auto"},
        {"model": "auto", "messages": [{"role": "robot", "content": "x"}]},
        {"model": "auto", "messages": USER, "temperature": 9},
        {"model": "auto", "messages": USER, "max_tokens": 0},
    ],
)
async def test_invalid_requests_get_openai_style_400(client, auth, body):
    resp = await client.post("/v1/chat/completions", json=body, headers=auth)
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["type"] == "invalid_request_error" and err["code"] == "invalid_request"


async def test_models_endpoint_hides_mock(client, auth):
    data = (await client.get("/v1/models", headers=auth)).json()["data"]
    assert [m["id"] for m in data] == ["groq/openai/gpt-oss-120b", "gemini/gemini-3.5-flash-lite"]
