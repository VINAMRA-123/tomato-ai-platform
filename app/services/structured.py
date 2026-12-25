"""Run a completion whose reply must satisfy a JSON schema (see guardrails/schema.py)."""

import logging

from app.core.errors import GatewayError
from app.guardrails.pii import redact_text
from app.guardrails.schema import SchemaSpec, check_reply, repair_messages
from app.providers.registry import ProviderRegistry
from app.services.budget import RequestBilling
from app.services.completion import Attempt, run_completion
from app.services.resilience import Resilience

logger = logging.getLogger("tomato.structured")


def _text(response: dict) -> str:
    message = (response.get("choices") or [{}])[0].get("message") or {}
    return message.get("content") or ""


def _bill(billing: RequestBilling, attempt: Attempt, response: dict) -> None:
    billing.add_call(attempt.model, response.get("usage"), len(_text(response)), attempt.waited_ms)


def _merged_usage(billing: RequestBilling) -> dict:
    prompt, completion, _ = billing.totals()
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


async def run_structured(
    registry: ProviderRegistry,
    candidates,
    payload: dict,
    chaos: str | None,
    res: Resilience,
    spec: SchemaSpec,
    billing: RequestBilling,
) -> tuple[dict, Attempt, bool]:
    """Returns (response, attempt, repaired). The reply content is validated, clean JSON.

    At most TWO provider calls: the first, and one repair retry that shows the model its
    own output plus the validation errors. A reply that is still invalid raises 422;
    unvalidated JSON is never passed on. Tool-call replies carry no JSON text, so they
    are returned as they are.
    """
    response, attempt = await run_completion(registry, candidates, payload, chaos, res)
    _bill(billing, attempt, response)
    if response["choices"][0]["message"].get("tool_calls"):
        return response, attempt, False

    reply = _text(response)
    clean, errors = check_reply(reply, spec)
    repaired = False
    if clean is None:
        repaired = True
        repair_payload = {**payload, "messages": repair_messages(payload["messages"], reply, errors)}
        response, attempt = await run_completion(registry, candidates, repair_payload, chaos, res)
        _bill(billing, attempt, response)
        reply = _text(response)
        clean, errors = check_reply(reply, spec)

    if clean is None:
        raise GatewayError(
            422,
            "schema_validation_failed",
            "The model's reply did not match the requested JSON schema, even after one repair attempt.",
            "invalid_response_error",
            extra={
                "validation_errors": errors,
                "last_output": redact_text(reply)[0][:2000],
                "repaired": True,
            },
        )
    response["choices"][0]["message"]["content"] = clean
    response["usage"] = _merged_usage(billing)
    return response, attempt, repaired
