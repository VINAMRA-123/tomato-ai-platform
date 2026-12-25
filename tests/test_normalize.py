from app.providers.normalize import StreamNormalizer, normalize_response


def test_response_gets_ids_and_tool_finish_reason():
    resp = normalize_response(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}],
                    },
                    "finish_reason": "stop",
                }
            ]
        }
    )
    call = resp["choices"][0]["message"]["tool_calls"][0]
    assert resp["id"].startswith("chatcmpl_") and resp["object"] == "chat.completion"
    assert call["id"].startswith("call_") and call["type"] == "function"
    assert resp["choices"][0]["finish_reason"] == "tool_calls"


def test_plain_stop_is_left_alone():
    resp = normalize_response(
        {"choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}
    )
    assert resp["choices"][0]["finish_reason"] == "stop"


def test_stream_assigns_distinct_indexes_to_indexless_tool_calls():
    norm = StreamNormalizer()
    one = norm({"choices": [{"delta": {"tool_calls": [{"function": {"name": "a", "arguments": "{}"}}]}}]})
    two = norm({"choices": [{"delta": {"tool_calls": [{"function": {"name": "b", "arguments": "{}"}}]}}]})
    c1 = one["choices"][0]["delta"]["tool_calls"][0]
    c2 = two["choices"][0]["delta"]["tool_calls"][0]
    assert (c1["index"], c2["index"]) == (0, 1)
    assert c1["id"] != c2["id"] and c1["type"] == c2["type"] == "function"


def test_stream_keeps_openai_style_fragments_on_same_index():
    norm = StreamNormalizer()
    head = norm({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_x", "function": {"name": "f", "arguments": ""}}]}}]})
    frag = norm({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"a":1}'}}]}}]})
    assert head["choices"][0]["delta"]["tool_calls"][0]["id"] == "call_x"
    assert "id" not in frag["choices"][0]["delta"]["tool_calls"][0]


def test_stream_finish_reason_fixed_only_after_tool_calls():
    norm = StreamNormalizer()
    norm({"choices": [{"delta": {"tool_calls": [{"function": {"name": "a", "arguments": "{}"}}]}}]})
    end = norm({"choices": [{"delta": {}, "finish_reason": "stop"}]})
    assert end["choices"][0]["finish_reason"] == "tool_calls"

    plain = StreamNormalizer()
    end = plain({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]})
    assert end["choices"][0]["finish_reason"] == "stop"


def test_stream_chunks_share_one_id():
    norm = StreamNormalizer()
    a = norm({"choices": [{"delta": {"content": "a"}}]})
    b = norm({"choices": [{"delta": {"content": "b"}}]})
    assert a["id"] == b["id"] and a["object"] == "chat.completion.chunk"
