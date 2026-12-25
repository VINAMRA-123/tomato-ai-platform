import json
import logging

import httpx

from tests.conftest import parse_sse, running_app
from tests.helpers import JSON_RF, USER, Upstream, completion_body, install, ledger_rows

PHONE, EMAIL, AADHAAR, PAN = "9876543210", "ravi.kumar@example.com", "2345 6789 0123", "ABCDE1234F"
RAW_PII = [PHONE, EMAIL, "2345 6789 0123", PAN, "९८७६५४३२१०"]


async def new_team(client, **body):
    resp = await client.post("/api/eval/team", json=body)
    return {"Authorization": f"Bearer {resp.json()['api_key']}"}


async def chat(client, headers, body):
    return await client.post("/v1/chat/completions", json=body, headers=headers)


def reply(text):
    def handler(body):
        return httpx.Response(200, json=completion_body(text, body["model"]))

    return Upstream(handler=handler)


# ==================================================================== PII in
async def test_provider_never_sees_pii_in_any_message_field(client, auth):
    groq, gemini = Upstream(), Upstream()
    install(client, groq, gemini)
    body = {
        "messages": [
            {"role": "system", "content": f"Agent contact {EMAIL}"},
            {"role": "user", "content": f"Call me on {PHONE}, aadhaar {AADHAAR}, PAN {PAN}. मेरा नंबर ९८७६५४३२१०"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": json.dumps({"p": PHONE})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": f"found {EMAIL}"},
            {"role": "user", "content": "thanks"},
        ]
    }
    resp = await chat(client, auth, body)
    assert resp.status_code == 200
    sent = json.dumps(groq.requests[0] if groq.requests else gemini.requests[0], ensure_ascii=False)
    for raw in RAW_PII:
        assert raw not in sent
    for token in ("[PHONE]", "[EMAIL]", "[AADHAAR]", "[PAN]"):
        assert token in sent
    assert resp.headers["x-tomato-pii-redacted"].startswith("AADHAAR=1")


async def test_no_pii_in_logs_even_when_things_fail(client, auth, caplog):
    caplog.set_level(logging.DEBUG)
    install(client, Upstream(status=500), Upstream(status=500))
    body = {"messages": [{"role": "user", "content": f"my number {PHONE} email {EMAIL} pan {PAN} aadhaar {AADHAAR}"}]}
    assert (await chat(client, auth, body)).status_code == 503
    assert "redacted PII" in caplog.text  # we do log that redaction happened ...
    for raw in RAW_PII:
        assert raw not in caplog.text  # ... but never the values


async def test_clean_requests_pass_through_unchanged(client, auth):
    groq, gemini = Upstream(), Upstream()
    install(client, groq, gemini)
    resp = await chat(client, auth, {"messages": [{"role": "user", "content": "pincode 560001, order 12345"}]})
    sent = (groq.requests or gemini.requests)[0]["messages"]
    assert sent == [{"role": "user", "content": "pincode 560001, order 12345"}]
    assert "x-tomato-pii-redacted" not in resp.headers


# =================================================================== PII out
async def test_pii_in_model_reply_is_redacted(client, auth):
    install(client, reply(f"Sure, call {PHONE} or mail {EMAIL}"), reply("unused"))
    resp = await chat(client, auth, {"messages": USER})
    text = resp.json()["choices"][0]["message"]["content"]
    assert text == "Sure, call [PHONE] or mail [EMAIL]"


async def test_pii_split_across_stream_chunks_is_redacted(client, auth):
    pieces = ["Sure, call 98765", "43210 or ", "mail ravi.ku", "mar@exam", "ple.com ", "today, thanks for asking!"]

    def handler(body):
        events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}]
        events += [{"choices": [{"index": 0, "delta": {"content": p}}]} for p in pieces]
        events += [
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}},
        ]
        raw = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx.Response(200, content=raw.encode())

    install(client, Upstream(handler=handler), Upstream(handler=handler))
    resp = await chat(client, auth, {"messages": USER, "stream": True})
    events = parse_sse(resp.text)
    assert events[-1] == "[DONE]"
    text = "".join(e["choices"][0]["delta"].get("content") or "" for e in events if isinstance(e, dict) and e.get("choices"))
    assert text == "Sure, call [PHONE] or mail [EMAIL] today, thanks for asking!"
    assert "98765" not in resp.text and "example.com" not in resp.text


async def test_output_redaction_can_be_switched_off(monkeypatch):
    async with running_app(monkeypatch, REDACT_OUTPUT="0") as client:
        install(client, reply(f"call {PHONE}"), reply("x"))
        key = (await client.post("/api/eval/team", json={})).json()["api_key"]
        resp = await chat(client, {"Authorization": f"Bearer {key}"}, {"messages": USER})
        assert PHONE in resp.json()["choices"][0]["message"]["content"]


# ==================================================================== topics
async def test_blocked_topic_is_refused_before_any_provider_or_spend(client):
    groq, gemini = Upstream(), Upstream()
    install(client, groq, gemini)
    h = await new_team(client, blocked_topics=["politics"], budget_inr=5)
    resp = await chat(client, h, {"messages": [{"role": "user", "content": "Who should I vote for in the election? my secret is xyzzy42"}]})
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["code"] == "blocked_topic" and err["topic"] == "politics"
    assert "xyzzy42" not in resp.text and "vote" not in resp.text  # never echoes the user's text
    assert not groq.requests and not gemini.requests
    assert await ledger_rows() == []


async def test_blocked_topic_allows_other_requests_and_other_teams(client):
    install(client, Upstream(), Upstream())
    strict = await new_team(client, blocked_topics=["politics"])
    open_ = await new_team(client)
    assert (await chat(client, strict, {"messages": [{"role": "user", "content": "explain photosynthesis"}]})).status_code == 200
    assert (await chat(client, open_, {"messages": [{"role": "user", "content": "tell me about politics"}]})).status_code == 200
    assert (await chat(client, strict, {"messages": [{"role": "user", "content": "tell me about politics"}]})).status_code == 400


async def test_blocked_topic_counts_against_rpm(client):
    h = await new_team(client, blocked_topics=["politics"], rpm=2)
    body = {"messages": [{"role": "user", "content": "politics"}]}
    codes = [(await chat(client, h, body)).status_code for _ in range(3)]
    assert codes == [400, 400, 429]


# ===================================================================== schema
def seq(*texts):
    """Upstream that answers with each text in turn."""
    calls = iter(texts)

    def handler(body):
        return httpx.Response(200, json=completion_body(next(calls), body["model"]))

    return Upstream(handler=handler)


def content(resp):
    return resp.json()["choices"][0]["message"]["content"]


async def test_valid_json_passes_and_schema_is_not_forwarded(client, auth):
    groq = seq('{"name": "Asha", "age": 30}')
    install(client, groq, groq)
    resp = await chat(client, auth, {"messages": USER, "response_format": JSON_RF})
    assert resp.status_code == 200 and json.loads(content(resp)) == {"name": "Asha", "age": 30}
    sent = groq.requests[0]
    assert "response_format" not in sent
    assert sent["messages"][0]["role"] == "system" and "JSON Schema" in sent["messages"][0]["content"]
    assert "x-tomato-schema-repair" not in resp.headers and len(groq.requests) == 1


async def test_fenced_json_is_cleaned(client, auth):
    groq = seq('```json\n{"name": "Asha", "age": 30}\n```')
    install(client, groq, groq)
    resp = await chat(client, auth, {"messages": USER, "response_format": JSON_RF})
    assert content(resp) == '{"name": "Asha", "age": 30}'


async def test_invalid_reply_gets_exactly_one_repair_and_usage_is_summed(client):
    groq = seq('{"name": "Asha"}', '{"name": "Asha", "age": 30}')
    install(client, groq, groq)
    h = await new_team(client, budget_inr=10)
    resp = await chat(client, h, {"messages": USER, "response_format": JSON_RF})
    assert resp.status_code == 200 and json.loads(content(resp))["age"] == 30
    assert resp.headers["x-tomato-schema-repair"] == "1"
    assert len(groq.requests) == 2
    repair = groq.requests[1]["messages"]
    assert repair[-2] == {"role": "assistant", "content": '{"name": "Asha"}'}
    assert "age" in repair[-1]["content"] and "not valid" in repair[-1]["content"]
    assert resp.json()["usage"]["total_tokens"] == 12  # two calls x 6
    (row,) = await ledger_rows()
    assert row["total_tokens"] == 12 and row["status"] == "settled"


async def test_repair_failure_is_a_422_with_details_and_both_calls_are_billed(client):
    groq = seq(f'not json at all {PHONE}', f'{{"name": "Asha", "age": "old {PHONE}"}}')
    install(client, groq, groq)
    h = await new_team(client, budget_inr=10)
    resp = await chat(client, h, {"messages": USER, "response_format": JSON_RF})
    assert resp.status_code == 422
    err = resp.json()["error"]
    assert err["code"] == "schema_validation_failed" and err["validation_errors"]
    assert PHONE not in resp.text and "[PHONE]" in err["last_output"]
    assert len(groq.requests) == 2  # never a third
    (row,) = await ledger_rows()
    assert row["total_tokens"] == 12 and row["status"] == "settled"


async def test_streaming_with_schema_validates_then_replays(client, auth):
    groq = seq('{"name": "Asha"}', '{"name": "Asha", "age": 30}')
    install(client, groq, groq)
    resp = await chat(client, auth, {"messages": USER, "response_format": JSON_RF, "stream": True, "stream_options": {"include_usage": True}})
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    assert events[-1] == "[DONE]"
    text = "".join(e["choices"][0]["delta"].get("content") or "" for e in events if isinstance(e, dict) and e.get("choices"))
    assert json.loads(text) == {"name": "Asha", "age": 30}
    assert events[-2]["usage"]["total_tokens"] == 12


async def test_invalid_schema_is_a_400_before_anything_else(client):
    groq = Upstream()
    install(client, groq, groq)
    h = await new_team(client, budget_inr=5)
    bad = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "banana"}}}
    resp = await chat(client, h, {"messages": USER, "response_format": bad})
    assert resp.status_code == 400 and resp.json()["error"]["code"] == "invalid_json_schema"
    assert not groq.requests and await ledger_rows() == []


async def test_json_object_mode(client, auth):
    groq = seq("[1, 2]", '{"ok": true}')
    install(client, groq, groq)
    resp = await chat(client, auth, {"messages": USER, "response_format": {"type": "json_object"}})
    assert resp.status_code == 200 and json.loads(content(resp)) == {"ok": True}
    assert len(groq.requests) == 2


async def test_tool_call_replies_skip_schema_validation(client, auth):
    def handler(body):
        msg = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
        return httpx.Response(200, json={"id": "x", "model": "m", "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    up = Upstream(handler=handler)
    install(client, up, up)
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
    resp = await chat(client, auth, {"messages": USER, "tools": tools, "response_format": JSON_RF})
    assert resp.status_code == 200 and resp.json()["choices"][0]["message"]["tool_calls"]
    assert len(up.requests) == 1


async def test_pii_inside_valid_json_is_redacted_string_by_string(client, auth):
    groq = seq(f'{{"name": "call {PHONE}", "age": 30}}')
    install(client, groq, groq)
    resp = await chat(client, auth, {"messages": USER, "response_format": JSON_RF})
    assert json.loads(content(resp)) == {"name": "call [PHONE]", "age": 30}


async def test_provider_failure_during_schema_request_is_still_handled(client, auth):
    install(client, Upstream(status=500), Upstream(status=500))
    resp = await chat(client, auth, {"messages": USER, "response_format": JSON_RF})
    assert resp.status_code == 503


async def test_repair_prompt_sent_to_the_provider_contains_no_pii(client, auth):
    groq = seq(f'{{"name": "Asha", "age": "call {PHONE}"}}', '{"name": "Asha", "age": 30}')
    install(client, groq, groq)
    assert (await chat(client, auth, {"messages": USER, "response_format": JSON_RF})).status_code == 200
    assert PHONE not in json.dumps(groq.requests[1])
