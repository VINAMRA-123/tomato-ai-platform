"""Fix provider quirks so every response looks like OpenAI's.

Known differences handled here (the Gemini OpenAI-compatibility endpoint is the
main offender):
  * tool_calls may lack an `id`, `type` or streaming `index`;
  * a response containing tool calls may report finish_reason "stop"
    instead of "tool_calls";
  * `id` / `object` / `created` may be missing.
The functions are pure so they can be unit-tested without any network.
"""

import time
import uuid


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def normalize_response(resp: dict) -> dict:
    resp.setdefault("id", _new_id("chatcmpl"))
    resp["object"] = "chat.completion"
    resp.setdefault("created", int(time.time()))
    for choice in resp.get("choices") or []:
        message = choice.get("message") or {}
        calls = message.get("tool_calls")
        if calls:
            for call in calls:
                if not call.get("id"):
                    call["id"] = _new_id("call")
                call.setdefault("type", "function")
            if choice.get("finish_reason") == "stop":
                choice["finish_reason"] = "tool_calls"
    return resp


class StreamNormalizer:
    """Stateful normalizer for one streaming response."""

    def __init__(self) -> None:
        self._id = _new_id("chatcmpl")
        self._created = int(time.time())
        self._next_index = 0
        self._seen: set[int] = set()
        self._saw_tool_calls = False

    def __call__(self, chunk: dict) -> dict:
        chunk.setdefault("id", self._id)
        chunk["object"] = "chat.completion.chunk"
        chunk.setdefault("created", self._created)

        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            for call in delta.get("tool_calls") or []:
                self._saw_tool_calls = True
                if call.get("index") is None:
                    # Providers that omit the index send each call complete in one delta.
                    call["index"] = self._next_index
                self._next_index = max(self._next_index, call["index"] + 1)
                if call["index"] not in self._seen:
                    self._seen.add(call["index"])
                    if not call.get("id"):
                        call["id"] = _new_id("call")
                    call.setdefault("type", "function")
            if choice.get("finish_reason") == "stop" and self._saw_tool_calls:
                choice["finish_reason"] = "tool_calls"
        return chunk
