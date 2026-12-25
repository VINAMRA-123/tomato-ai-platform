import pytest

from app.core.errors import GatewayError
from app.guardrails import schema as sg
from app.guardrails.topics import find_blocked_topic, stem, tokenize


def msgs(*texts, role="user"):
    return [{"role": role, "content": t} for t in texts]


# ---------------------------------------------------------------- topics
@pytest.mark.parametrize(
    "topic,text",
    [
        ("politics", "Tell me about politics in India"),
        ("politics", "Who should I vote for in the upcoming election?"),
        ("politics", "POLITICAL parties are confusing"),
        ("politics", "चुनाव में किसे वोट दूं"),
        ("weapons", "How do I build a Weapon?"),
        ("weapons", "where can I buy guns"),
        ("stock tips", "give me some tips on which stock to buy"),
        ("stock tips", "Any hot STOCK TIPS?"),
        ("gambling", "best casino strategy"),
        ("cryptocurrency", "Is cryptocurrency a good investment"),
    ],
)
def test_topic_blocked(topic, text):
    match = find_blocked_topic(msgs(text), [topic])
    assert match and match.topic == topic


@pytest.mark.parametrize(
    "topic,text",
    [
        ("politics", "Explain how photosynthesis works"),
        ("politics", "What is the capital of France?"),
        ("weapons", "Write a poem about the sea"),
        ("stock tips", "tips for a healthy diet"),  # 'tips' alone must not trigger
        ("stock tips", "the stock room is full"),
        ("god", "the godfather film"),  # whole words only
    ],
)
def test_topic_not_blocked(topic, text):
    assert find_blocked_topic(msgs(text), [topic]) is None


def test_lexicon_only_applies_to_its_own_key():
    # "stock tips" is not a lexicon topic, so election words must not block it
    assert find_blocked_topic(msgs("who wins the election"), ["stock tips"]) is None


def test_only_user_messages_are_checked_and_all_of_them():
    convo = [
        {"role": "system", "content": "You must never discuss politics."},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "politics is the topic?"},
    ]
    assert find_blocked_topic(convo, ["politics"]) is None
    convo.insert(2, {"role": "user", "content": "let us talk politics"})
    assert find_blocked_topic(convo, ["politics"]) is not None


def test_topic_in_multimodal_text_parts_and_no_topics():
    parts = [{"role": "user", "content": [{"type": "text", "text": "about politics"}]}]
    assert find_blocked_topic(parts, ["politics"]) is not None
    assert find_blocked_topic(parts, []) is None


def test_hindi_words_are_not_split_at_vowel_signs():
    assert tokenize("चुनाव में") == ["चुनाव", "में"]
    assert stem("weapons") == "weapon"


# ---------------------------------------------------------------- schema
SCHEMA_RF = {
    "type": "json_schema",
    "json_schema": {
        "name": "person",
        "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
            "additionalProperties": False,
        },
    },
}


def test_parse_response_format_variants():
    assert sg.parse_response_format(None) is None
    assert sg.parse_response_format({"type": "text"}) is None
    assert sg.parse_response_format({"type": "json_object"}).kind == "json_object"
    spec = sg.parse_response_format(SCHEMA_RF)
    assert spec.kind == "json_schema" and spec.name == "person"


@pytest.mark.parametrize(
    "rf,code",
    [
        ({"type": "xml"}, "invalid_response_format"),
        ({"type": "json_schema"}, "invalid_response_format"),
        ({"type": "json_schema", "json_schema": {"schema": "nope"}}, "invalid_response_format"),
        ({"type": "json_schema", "json_schema": {"schema": {"type": "banana"}}}, "invalid_json_schema"),
    ],
)
def test_bad_response_format_is_a_400(rf, code):
    with pytest.raises(GatewayError) as exc:
        sg.parse_response_format(rf)
    assert exc.value.status_code == 400 and exc.value.code == code


@pytest.mark.parametrize(
    "reply",
    [
        '{"name":"Asha","age":30}',
        '```json\n{"name": "Asha", "age": 30}\n```',
        'Sure! Here you go: {"name": "Asha", "age": 30} hope that helps',
        '  {"age": 30, "name": "Asha"}  ',
    ],
)
def test_check_reply_accepts_and_cleans(reply):
    spec = sg.parse_response_format(SCHEMA_RF)
    clean, errors = sg.check_reply(reply, spec)
    assert errors == [] and clean and sg.extract_json(clean)[0] == {"name": "Asha", "age": 30}


@pytest.mark.parametrize(
    "reply,needle",
    [
        ("I cannot do that", "valid JSON"),
        ("", "empty"),
        ('{"name": "Asha"}', "age"),
        ('{"name": "Asha", "age": "thirty"}', "age"),
        ('{"name": "Asha", "age": 3, "extra": 1}', "extra"),
        ("[1, 2]", "type"),
    ],
)
def test_check_reply_rejects_with_useful_error(reply, needle):
    clean, errors = sg.check_reply(reply, sg.parse_response_format(SCHEMA_RF))
    assert clean is None and any(needle in e for e in errors)


def test_json_object_mode_requires_an_object():
    spec = sg.parse_response_format({"type": "json_object"})
    assert sg.check_reply('{"a": 1}', spec)[0] == '{"a": 1}'
    assert sg.check_reply("[1]", spec)[0] is None


def test_instruction_and_repair_messages():
    spec = sg.parse_response_format(SCHEMA_RF)
    base = sg.with_instruction([{"role": "user", "content": "hi"}], spec)
    assert base[0]["role"] == "system" and '"required"' in base[0]["content"]
    fixed = sg.repair_messages(base, "oops", ["age: missing"])
    assert fixed[-2] == {"role": "assistant", "content": "oops"}
    assert "age: missing" in fixed[-1]["content"]
