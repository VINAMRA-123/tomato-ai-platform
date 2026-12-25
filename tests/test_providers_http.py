import json

import httpx
import pytest

from app.providers.base import (
    ProviderAuthError,
    ProviderBadRequest,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider

SECRET = "sk-super-secret-key"
PAYLOAD = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


def provider(handler, cls=GroqProvider):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return cls("https://upstream.test/v1", SECRET, client)


def sse(*events) -> bytes:
    lines = [f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events]
    return "".join(lines).encode()


OK_BODY = {
    "id": "x",
    "object": "chat.completion",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}


async def test_complete_success_and_request_shape():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=OK_BODY)

    resp = await provider(handler).complete({**PAYLOAD, "stream_options": {"include_usage": True}})
    assert resp["choices"][0]["message"]["content"] == "hello"
    assert resp["usage"]["total_tokens"] == 5
    assert seen["url"] == "https://upstream.test/v1/chat/completions"
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["body"]["stream"] is False and "stream_options" not in seen["body"]


@pytest.mark.parametrize(
    "status, exc",
    [
        (429, ProviderRateLimited),
        (500, ProviderUnavailable),
        (503, ProviderUnavailable),
        (504, ProviderTimeout),
        (401, ProviderAuthError),
        (400, ProviderBadRequest),
        (404, ProviderBadRequest),
    ],
)
async def test_status_codes_map_to_error_types(status, exc):
    p = provider(lambda r: httpx.Response(status, json={"error": {"message": "nope"}}))
    with pytest.raises(exc) as info:
        await p.complete(PAYLOAD)
    assert info.value.status_code == status and info.value.provider == "groq"
    assert info.value.message == "nope"


async def test_retry_after_is_parsed():
    p = provider(lambda r: httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow"}}))
    with pytest.raises(ProviderRateLimited) as info:
        await p.complete(PAYLOAD)
    assert info.value.retry_after == 7.0


async def test_gemini_list_shaped_error_body():
    body = [{"error": {"code": 429, "message": "quota exceeded"}}]
    p = provider(lambda r: httpx.Response(429, json=body), GeminiProvider)
    with pytest.raises(ProviderRateLimited) as info:
        await p.complete(PAYLOAD)
    assert info.value.message == "quota exceeded" and info.value.provider == "gemini"


async def test_timeout_and_connection_errors():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderTimeout):
        await provider(timeout).complete(PAYLOAD)
    with pytest.raises(ProviderUnavailable):
        await provider(refused).complete(PAYLOAD)


async def test_secret_never_appears_in_errors():
    echo = {"error": {"message": f"bad key {SECRET} rejected"}}
    p = provider(lambda r: httpx.Response(500, json=echo))
    with pytest.raises(ProviderUnavailable) as info:
        await p.complete(PAYLOAD)
    assert SECRET not in info.value.message and SECRET not in str(info.value)
    assert "***" in info.value.message

    p = provider(lambda r: httpx.Response(200, content=sse(echo)))
    with pytest.raises(ProviderUnavailable) as info:
        _ = [c async for c in p.stream(PAYLOAD)]
    assert SECRET not in info.value.message


async def test_invalid_json_body_is_unavailable():
    with pytest.raises(ProviderUnavailable):
        await provider(lambda r: httpx.Response(200, text="<html>oops</html>")).complete(PAYLOAD)


async def test_stream_parses_chunks_and_stops_at_done():
    chunks = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "he"}}]},
        {"choices": [{"index": 0, "delta": {"content": "llo"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
    ]
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse(*chunks, "[DONE]", {"ignored": True}))

    got = [c async for c in provider(handler).stream(PAYLOAD)]
    assert len(got) == 4
    assert got[-1]["usage"]["total_tokens"] == 5
    assert seen["body"]["stream"] is True and seen["body"]["stream_options"] == {"include_usage": True}
    assert len({c["id"] for c in got}) == 1


async def test_stream_error_status_raises_before_first_chunk():
    p = provider(lambda r: httpx.Response(429, json={"error": {"message": "limit"}}))
    stream = p.stream(PAYLOAD)
    with pytest.raises(ProviderRateLimited):
        await stream.__anext__()


async def test_stream_error_event_and_malformed_chunk():
    p = provider(lambda r: httpx.Response(200, content=sse({"error": {"message": "overloaded"}})))
    with pytest.raises(ProviderUnavailable, match="overloaded"):
        _ = [c async for c in p.stream(PAYLOAD)]

    p = provider(lambda r: httpx.Response(200, content=b"data: {not json\n\n"))
    with pytest.raises(ProviderUnavailable, match="malformed"):
        _ = [c async for c in p.stream(PAYLOAD)]


async def test_gemini_style_tool_call_stream_is_normalized():
    """Gemini sends complete, id-less, index-less tool calls with finish_reason 'stop'."""
    events = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [
            {"function": {"name": "get_weather", "arguments": '{"city":"Pune"}'}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"function": {"name": "get_time", "arguments": '{"tz":"IST"}'}}]}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    p = provider(lambda r: httpx.Response(200, content=sse(*events, "[DONE]")), GeminiProvider)
    got = [c async for c in p.stream(PAYLOAD)]
    calls = [tc for c in got for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert [c["index"] for c in calls] == [0, 1]
    assert all(c["id"].startswith("call_") and c["type"] == "function" for c in calls)
    assert got[-1]["choices"][0]["finish_reason"] == "tool_calls"
