import pytest

from app.core.errors import GatewayError
from app.services.prompts import extract_variables, render, validate_messages, validate_name

T = [{"role": "system", "content": "You help {{ team }}."}, {"role": "user", "content": "Ticket: {{ticket}} / {{team}}"}]


def test_variables_are_found_once_in_order():
    assert extract_variables(T) == ["team", "ticket"]
    assert extract_variables([{"role": "user", "content": "no vars {single} { {x} }"}]) == []


def test_render_substitutes_everywhere():
    out = render(T, {"team": "Tomato", "ticket": "refund please", "unused": 1})
    assert out[0]["content"] == "You help Tomato." and out[1]["content"] == "Ticket: refund please / Tomato"


def test_missing_variable_is_an_error_not_an_empty_string():
    with pytest.raises(GatewayError) as e:
        render(T, {"team": "x"})
    assert e.value.code == "prompt_variable_missing" and e.value.extra["missing"] == ["ticket"]


def test_values_are_inserted_literally_and_never_expanded_again():
    out = render(T, {"team": "{{ticket}}", "ticket": "{{team}}"})
    assert out[1]["content"] == "Ticket: {{team}} / {{ticket}}"


def test_numbers_and_bools_ok_objects_rejected():
    assert render([{"role": "user", "content": "{{a}} {{b}} {{c}}"}], {"a": 3, "b": 2.5, "c": True})[0]["content"] == "3 2.5 true"
    with pytest.raises(GatewayError):
        render([{"role": "user", "content": "{{a}}"}], {"a": {"x": 1}})
    with pytest.raises(GatewayError):
        render(T, ["not", "a", "dict"])


@pytest.mark.parametrize("name", ["", "A", "-x", "has space", "x" * 65, None, 5])
def test_bad_names_rejected(name):
    with pytest.raises(GatewayError):
        validate_name(name)


@pytest.mark.parametrize(
    "messages",
    [[], "x", [{"role": "user"}], [{"role": "tool", "content": "x"}], [{"role": "user", "content": 5}], [{"role": "user", "content": "x"}] * 21,
     [{"role": "user", "content": "x" * 20_001}]],
)
def test_bad_messages_rejected(messages):
    with pytest.raises(GatewayError):
        validate_messages(messages)
