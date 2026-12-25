"""Structured-output guard: make `response_format` JSON-schema requests reliable.

Providers differ a lot in how well they honour json_schema natively (some 400, some
ignore it), so the gateway does it itself, the same way for everyone:

  1. validate the schema when the request arrives (a broken schema is the caller's
     bug -> 400 now, not a mysterious failure later);
  2. do NOT forward `response_format`; add a system instruction carrying the schema;
  3. parse the reply (tolerating ```json fences and a little surrounding prose) and
     validate it with jsonschema;
  4. if it is invalid, ONE repair retry: show the model its own output and the exact
     validation errors;
  5. still invalid -> 422 `schema_validation_failed`. Never pass unvalidated JSON on.
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from jsonschema import exceptions as js_exceptions
from jsonschema import validators

from app.core.errors import GatewayError
from app.guardrails.pii import redact_str

_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```\s*$", re.DOTALL)


@dataclass(frozen=True)
class SchemaSpec:
    schema: dict[str, Any]
    name: str
    kind: str  # "json_schema" | "json_object"


def parse_response_format(response_format: dict | None) -> SchemaSpec | None:
    """None when no validation is requested. Raises GatewayError(400) for bad input."""
    if not response_format:
        return None
    kind = response_format.get("type")
    if kind in (None, "text"):
        return None
    if kind == "json_object":
        return SchemaSpec({"type": "object"}, "json_object", "json_object")
    if kind != "json_schema":
        raise GatewayError(
            400, "invalid_response_format", "response_format.type must be text, json_object or json_schema."
        )
    spec = response_format.get("json_schema")
    schema = spec.get("schema") if isinstance(spec, dict) else None
    if not isinstance(schema, dict):
        raise GatewayError(
            400, "invalid_response_format", "response_format.json_schema.schema must be a JSON object."
        )
    try:
        validators.validator_for(schema).check_schema(schema)
    except js_exceptions.SchemaError as exc:
        raise GatewayError(400, "invalid_json_schema", f"Invalid JSON schema: {exc.message}") from exc
    return SchemaSpec(schema, str(spec.get("name") or "response"), "json_schema")


def instruction(spec: SchemaSpec) -> str:
    if spec.kind == "json_object":
        return "Reply with ONLY a single valid JSON object. No prose and no markdown fences."
    return (
        "Reply with ONLY a single JSON value that conforms to the JSON Schema below. "
        "No prose and no markdown fences.\nJSON Schema:\n"
        + json.dumps(spec.schema, separators=(",", ":"))
    )


def with_instruction(messages: list[dict], spec: SchemaSpec) -> list[dict]:
    return [{"role": "system", "content": instruction(spec)}, *messages]


def extract_json(text: str) -> tuple[Any, str | None]:
    """Find the JSON value in a model reply. Returns (value, None) or (None, error)."""
    if not isinstance(text, str) or not text.strip():
        return None, "the reply was empty"
    candidate = text.strip()
    fenced = _FENCE.match(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        return json.loads(candidate), None
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(candidate):
        if ch in "{[":
            try:
                value, _ = decoder.raw_decode(candidate[i:])
                return value, None
            except ValueError:
                continue
    return None, "the reply did not contain valid JSON"


def validate(value: Any, spec: SchemaSpec) -> list[str]:
    """Human-readable validation errors; empty list means valid."""
    validator = validators.validator_for(spec.schema)(spec.schema)
    errors = sorted(validator.iter_errors(value), key=lambda e: list(map(str, e.path)))
    # jsonschema quotes the offending value in its message ("'x' is not of type ..."), and
    # that value is model output that may contain PII, so redact before it is shown to
    # the caller or sent back to a provider in the repair prompt.
    return [
        redact_str(f"{'/'.join(map(str, e.path)) or '(root)'}: {e.message}")[:300] for e in errors[:5]
    ]


def check_reply(text: str, spec: SchemaSpec) -> tuple[str | None, list[str]]:
    """Return (clean_json_text, errors). clean_json_text is set only when valid."""
    value, parse_error = extract_json(text)
    if parse_error:
        return None, [parse_error]
    errors = validate(value, spec)
    if errors:
        return None, errors
    return json.dumps(value, ensure_ascii=False), []


def repair_messages(messages: list[dict], bad_reply: str, errors: list[str]) -> list[dict]:
    return [
        *messages,
        {"role": "assistant", "content": redact_str(bad_reply)},
        {
            "role": "user",
            "content": (
                "Your previous reply was not valid. Problems: "
                + "; ".join(errors)
                + "\nReply again with ONLY the corrected JSON."
            ),
        },
    ]
