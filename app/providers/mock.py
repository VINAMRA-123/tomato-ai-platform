"""Hidden deterministic provider for tests and load tests.

It never touches the network, so it burns no free-tier quota and has no latency
of its own, which makes gateway overhead measurable.

Behaviour is driven by the last user message:
  * contains "tool:<name>" and tools were supplied -> returns a tool call to <name>
    (unless the conversation already ends with a tool result: then it answers in text)
  * contains "MOCK_429" / "MOCK_500"                  -> raises that provider error
  * contains "MOCK_MIDSTREAM_FAIL" (streaming)         -> fails after the first chunk
  * otherwise                                         -> echoes "mock reply: <text>"
"""

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator

from app.providers.base import Provider, ProviderRateLimited, ProviderUnavailable


def _last_user_text(payload: dict) -> str:
    for message in reversed(payload.get("messages", [])):
        if message.get("role") == "user":
            content = message.get("content")
            return content if isinstance(content, str) else json.dumps(content)
    return ""


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockProvider(Provider):
    name = "mock"
    hidden = True

    def __init__(self, latency_ms: float = 0.0) -> None:
        self.latency_ms = latency_ms  # simulated provider think-time, for load tests

    def _plan(self, payload: dict) -> tuple[str | None, dict | None]:
        text = _last_user_text(payload)
        if "MOCK_429" in text:
            raise ProviderRateLimited(self.name, "mock rate limit", 429, retry_after=1.0)
        if "MOCK_500" in text:
            raise ProviderUnavailable(self.name, "mock upstream failure", 500)
        messages = payload.get("messages", [])
        if messages and messages[-1].get("role") == "tool":
            return f"mock reply: the tool returned {messages[-1].get('content')}", None
        match = re.search(r"tool:([A-Za-z0-9_\-]+)", text)
        if match and payload.get("tools"):
            return None, {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": match.group(1), "arguments": '{"city": "Pune"}'},
            }
        return f"mock reply: {text}", None

    def _usage(self, payload: dict, out_text: str) -> dict:
        prompt = sum(_tokens(json.dumps(m.get("content", ""))) for m in payload["messages"])
        completion = _tokens(out_text)
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    async def complete(self, payload: dict) -> dict:
        text, call = self._plan(payload)
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        message = {"role": "assistant", "content": text}
        if call:
            message["tool_calls"] = [call]
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if call else "stop",
                }
            ],
            "usage": self._usage(payload, text or json.dumps(call)),
        }

    async def stream(self, payload: dict) -> AsyncIterator[dict]:
        text, call = self._plan(payload)
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        base = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": payload["model"],
        }

        def chunk(delta: dict, finish: str | None = None) -> dict:
            return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        yield chunk({"role": "assistant", "content": ""})
        if call:
            first = {**call, "index": 0, "function": {"name": call["function"]["name"], "arguments": ""}}
            yield chunk({"tool_calls": [first]})
            yield chunk(
                {"tool_calls": [{"index": 0, "function": {"arguments": call["function"]["arguments"]}}]}
            )
            finish = "tool_calls"
        else:
            words = text.split(" ")
            for i, word in enumerate(words):
                yield chunk({"content": word + (" " if i < len(words) - 1 else "")})
                if "MOCK_MIDSTREAM_FAIL" in _last_user_text(payload) and i == 0:
                    raise ProviderUnavailable(self.name, "mock stream broke", 500)
            finish = "stop"
        yield chunk({}, finish)
        if (payload.get("stream_options") or {}).get("include_usage"):
            yield {**base, "choices": [], "usage": self._usage(payload, text or json.dumps(call))}
