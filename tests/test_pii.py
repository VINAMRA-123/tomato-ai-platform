import itertools
import json
import random

import pytest

from app.guardrails.pii import (
    StreamRedactor,
    redact_messages,
    redact_response,
    redact_text,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("call 9876543210 now", "call [PHONE] now"),
        ("call 98765 43210 now", "call [PHONE] now"),
        ("call 987-654-3210 now", "call [PHONE] now"),
        ("+91 98765 43210", "[PHONE]"),
        ("+91-9876543210", "[PHONE]"),
        ("0091 9876543210", "[PHONE]"),
        ("919876543210", "[PHONE]"),
        ("09876543210", "[PHONE]"),
        ("mail me: Ravi.K+tag@mail.example.co.in!", "mail me: [EMAIL]!"),
        ("pan ABCDE1234F ok", "pan [PAN] ok"),
        ("pan abcde1234f ok", "pan [PAN] ok"),
        ("aadhaar 2345 6789 0123", "aadhaar [AADHAAR]"),
        ("aadhaar 234567890123", "aadhaar [AADHAAR]"),
        ("aadhaar 2345-6789-0123.", "aadhaar [AADHAAR]."),
        ("मेरा नंबर ९८७६५४३२१० है", "मेरा नंबर [PHONE] है"),
        ("आधार २३४५ ६७८९ ०१२३", "आधार [AADHAAR]"),
        ("ईमेल ravi@example.com", "ईमेल [EMAIL]"),
        ("a@b.com and 9876543210 and ABCDE1234F", "[EMAIL] and [PHONE] and [PAN]"),
    ],
)
def test_detects(text, expected):
    assert redact_text(text)[0] == expected


@pytest.mark.parametrize(
    "text",
    [
        "pincode 560001",
        "date 2024-01-15 and time 10:30",
        "number 1234567890",  # 10 digits but cannot start with 1-5
        "order 5555555555",
        "invoice 12345678",
        "card 4111 1111 1111 1111",
        "version 3.12.3",
        "price Rs 1,25,000",
        "ABCD1234F",  # 4 letters
        "ABCDEF1234F",  # 6 letters
        "user@localhost",  # no TLD
        "ratio 98765432101234",  # 14 digits
    ],
)
def test_no_false_positives(text):
    assert redact_text(text) == (text, {})


def test_counts_not_values():
    _, counts = redact_text("9876543210 a@b.com c@d.com")
    assert dict(counts) == {"PHONE": 1, "EMAIL": 2}


def test_redact_messages_covers_every_place_pii_can_hide():
    messages = [
        {"role": "system", "content": "support bot"},
        {"role": "user", "content": "my phone 9876543210"},
        {"role": "user", "content": [{"type": "text", "text": "mail a@b.com"}, {"type": "image_url", "image_url": {"url": "x"}}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": json.dumps({"phone": "9876543210", "n": 9876543210, "ok": 5})}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "PAN ABCDE1234F"},
    ]
    snapshot = json.dumps(messages)
    out, counts = redact_messages(messages)
    assert json.dumps(messages) == snapshot  # input untouched
    blob = json.dumps(out)
    for leaked in ("9876543210", "a@b.com", "ABCDE1234F"):
        assert leaked not in blob
    args = json.loads(out[3]["tool_calls"][0]["function"]["arguments"])  # still valid JSON
    assert args == {"phone": "[PHONE]", "n": "[PHONE]", "ok": 5}
    assert out[2]["content"][1] == messages[2]["content"][1]
    assert dict(counts) == {"PHONE": 3, "EMAIL": 1, "PAN": 1}


def test_untouched_tool_arguments_keep_exact_bytes():
    raw = '{"city":   "Pune"}'
    out, _ = redact_messages([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": raw}}]}])
    assert out[0]["tool_calls"][0]["function"]["arguments"] == raw


def test_redact_response_only_touches_text():
    resp = {"choices": [{"message": {"content": "call 9876543210", "tool_calls": [{"function": {"arguments": '{"n": 9876543210}'}}]}}]}
    counts = redact_response(resp)
    assert resp["choices"][0]["message"]["content"] == "call [PHONE]"
    assert "9876543210" in resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert counts["PHONE"] == 1


# ------------------------------------------------------------------ streaming
def _chunk(content=None, finish=None, role=None, index=0):
    delta = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    return {"id": "x", "model": "m", "choices": [{"index": index, "delta": delta, "finish_reason": finish}]}


def _run(pieces, with_role=True):
    r = StreamRedactor()
    out = []
    if with_role:
        out += r.feed(_chunk("", role="assistant"))
    for p in pieces:
        out += r.feed(_chunk(p))
    out += r.feed(_chunk(None, finish="stop"))
    out += r.flush()
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in out if c.get("choices"))
    return text, out


SAMPLES = [
    "Sure! Call me on 9876543210 or email ravi.kumar@example.com anytime, my PAN is ABCDE1234F.",
    "Aadhaar 2345 6789 0123 and phone +91 98765 43210, thanks.",
    "No pii here, just a perfectly ordinary sentence that is longer than the hold window for sure.",
    "x" * 60 + " 9876543210",
    "averyveryverylongemailaddress.with.many.parts.and.more.parts@subdomain.example-domain.co.in end",
    "मेरा नंबर ९८७६५४३२१० है और ईमेल a@b.com",
    "9876543210",
    "ends with number 98765 43210",
]


@pytest.mark.parametrize("sample", SAMPLES)
def test_stream_equals_full_redaction_for_every_two_way_split(sample):
    expected = redact_text(sample)[0]
    for i in range(len(sample) + 1):
        assert _run([sample[:i], sample[i:]])[0] == expected, f"split at {i}"


@pytest.mark.parametrize("sample", SAMPLES)
def test_stream_equals_full_redaction_char_by_char_and_random_chunks(sample):
    expected = redact_text(sample)[0]
    assert _run(list(sample))[0] == expected
    rng = random.Random(7)
    for _ in range(50):
        pieces, i = [], 0
        while i < len(sample):
            n = rng.randint(1, 12)
            pieces.append(sample[i : i + n])
            i += n
        assert _run(pieces)[0] == expected


def test_pii_never_appears_in_any_single_emitted_chunk():
    sample = SAMPLES[0]
    _, chunks = _run(list(sample))
    for c in chunks:
        content = c["choices"][0]["delta"].get("content") or ""
        assert "98765" not in content and "@example" not in content and "ABCDE" not in content


def test_stream_passes_through_role_finish_usage_and_tool_calls():
    r = StreamRedactor()
    role = _chunk("", role="assistant")
    assert r.feed(role) == [role]
    tool = {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}, "finish_reason": None}]}
    assert r.feed(tool) == [tool]
    usage = {"choices": [], "usage": {"total_tokens": 3}}
    assert r.feed(usage) == [usage]
    fin = _chunk(None, finish="tool_calls")
    assert r.feed(fin) == [fin]


def test_stream_chunks_emptied_by_buffering_are_dropped_and_flush_releases_tail():
    r = StreamRedactor()
    assert r.feed(_chunk("short")) == []  # held back entirely
    tail = r.flush()
    assert len(tail) == 1 and tail[0]["choices"][0]["delta"]["content"] == "short"


def test_stream_choices_are_buffered_independently():
    r = StreamRedactor()
    out = []
    for i in range(2):
        out += r.feed(_chunk("call 98765", index=i))
    for i in range(2):
        out += r.feed(_chunk("43210 bye", index=i))
        out += r.feed(_chunk(None, finish="stop", index=i))
    by_index = {0: "", 1: ""}
    for c in out:
        by_index[c["choices"][0]["index"]] += c["choices"][0]["delta"].get("content") or ""
    assert by_index == {0: "call [PHONE] bye", 1: "call [PHONE] bye"}
