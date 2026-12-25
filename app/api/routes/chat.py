"""POST /v1/chat/completions: the gateway's hot path.

Order of work (each step can reject the request before the next one costs anything):

  authenticate -> rate limit -> blocked topics -> PII redaction -> schema prep ->
  route -> budget reserve -> semantic cache -> provider call (+ schema repair) ->
  output redaction -> settle the budget, write the ledger, store in the cache and emit
  the trace (all off the critical path)

The hot path ends when the response (or, for streams, the last chunk) has been sent.
Ledger writes, cache stores, trace emits, latency and breaker bookkeeping all happen in
background tasks.
"""

import copy
import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, Header
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.deps import (
    authenticate,
    get_cache,
    get_limits,
    get_registry,
    get_resilience,
    get_tracer,
)
from app.core.background import spawn
from app.core.config import Settings, get_settings
from app.core.errors import GatewayError, error_body
from app.guardrails import schema as schema_guard
from app.guardrails.pii import StreamRedactor, redact_json_value, redact_messages, redact_response
from app.guardrails.topics import find_blocked_topic
from app.providers.base import ProviderError
from app.providers.catalog import resolve_model
from app.providers.registry import ProviderRegistry
from app.schemas.chat import ChatRequest
from app.services.auth import AuthContext
from app.services.budget import MICRO, RequestBilling, estimate_tokens
from app.services.cache import SemanticCache, last_user_text, make_scope
from app.services import prompts as prompt_registry
from app.services.completion import Attempt, open_stream, run_completion
from app.services.limits import Limits
from app.services.resilience import Resilience
from app.services.router import POLICIES, plan_candidates
from app.services.structured import run_structured
from app.services.traces import RequestTrace, TraceRecorder

logger = logging.getLogger("tomato.chat")
router = APIRouter()


def _parse_chaos(header: str | None, settings: Settings, registry: ProviderRegistry) -> str | None:
    """X-Tomato-Chaos: fail-provider=<name>. Honoured only when eval hooks are on."""
    if not header or not settings.tomato_eval_hooks:
        return None
    key, _, value = header.partition("=")
    if key.strip().lower() != "fail-provider":
        return None
    name = value.strip().lower()
    return name if name in registry.providers else None


def _headers(request_id: str, attempt: Attempt, extra: dict[str, str] | None = None) -> dict[str, str]:
    return {
        "X-Request-Id": request_id,
        "X-Tomato-Provider": attempt.model.provider,
        "X-Tomato-Model": attempt.model.id,
        "X-Tomato-Attempts": str(attempt.attempts),
        **(extra or {}),
    }


def _sse(data: dict | str) -> bytes:
    body = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"))
    return f"data: {body}\n\n".encode()


def _estimate(payload: dict, candidates, repair_possible: bool) -> tuple[int, int]:
    """Worst-case (micro-INR, tokens) for a request: input + max_tokens, at the most
    expensive candidate's prices. Doubled when a schema repair call may follow."""
    est_in = estimate_tokens(payload["messages"]) + (estimate_tokens(payload["tools"]) if payload.get("tools") else 0)
    max_out = payload["max_tokens"]
    price_in = max(m.price_in_inr_per_mtok for m in candidates)
    price_out = max(m.price_out_inr_per_mtok for m in candidates)
    factor = 2 if repair_possible else 1
    return round((est_in * price_in + max_out * price_out) * factor), (est_in + max_out) * factor


def _estimate_prompt_tokens(payload: dict) -> int:
    return estimate_tokens(payload["messages"]) + (estimate_tokens(payload["tools"]) if payload.get("tools") else 0)


def _pii_header(counts) -> dict[str, str]:
    if not counts:
        return {}
    return {"X-Tomato-Pii-Redacted": ",".join(f"{k}={v}" for k, v in sorted(counts.items()))}


def _redact_reply(response: dict, spec) -> None:
    """Redact assistant text in a non-streaming response. A schema-validated reply is
    redacted string-by-string so it stays valid JSON."""
    message = response["choices"][0]["message"]
    if spec is not None and not message.get("tool_calls") and isinstance(message.get("content"), str):
        from collections import Counter

        value = json.loads(message["content"])
        message["content"] = json.dumps(redact_json_value(value, Counter(), numbers=False), ensure_ascii=False)
    else:
        redact_response(response)


def _synthesize_stream(response: dict, include_usage: bool) -> list[dict]:
    """Turn a finished (validated) response into SSE chunks, for stream + schema requests."""
    choice = response["choices"][0]
    base = {
        "id": response.get("id", "chatcmpl-tomato"),
        "object": "chat.completion.chunk",
        "created": response.get("created", int(time.time())),
        "model": response["model"],
    }
    content = choice["message"].get("content") or ""

    def chunk(delta: dict, finish: str | None = None) -> dict:
        return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    chunks = [chunk({"role": "assistant", "content": ""})]
    if choice["message"].get("tool_calls"):
        calls = [{**c, "index": i} for i, c in enumerate(choice["message"]["tool_calls"])]
        chunks.append(chunk({"tool_calls": calls}))
    else:
        chunks.append(chunk({"content": content}))
    chunks.append(chunk({}, choice.get("finish_reason") or "stop"))
    if include_usage:
        chunks.append({**base, "choices": [], "usage": response.get("usage")})
    return chunks


def _content_of(chunk: dict) -> str:
    return "".join((c.get("delta") or {}).get("content") or "" for c in chunk.get("choices") or [])


def _cacheable(response: dict) -> bool:
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return (
        choice.get("finish_reason") == "stop"
        and not message.get("tool_calls")
        and isinstance(message.get("content"), str)
        and message["content"].strip() != ""
    )


def _fill_trace(trace: RequestTrace, attempt: Attempt, billing: RequestBilling, overhead_from: float) -> None:
    prompt, completion, cost = billing.totals()
    trace.provider, trace.model, trace.attempts = attempt.model.provider, attempt.model.id, attempt.attempts
    trace.prompt_tokens, trace.completion_tokens, trace.cost_micro_inr = prompt, completion, cost
    trace.overhead_ms = max(overhead_from - billing.waited_ms, 0.0)


@router.post("/v1/chat/completions")
async def chat_completions(
    body: ChatRequest,
    auth: AuthContext = Depends(authenticate),
    registry: ProviderRegistry = Depends(get_registry),
    settings: Settings = Depends(get_settings),
    res: Resilience = Depends(get_resilience),
    limits: Limits = Depends(get_limits),
    cache: SemanticCache = Depends(get_cache),
    tracer: TraceRecorder = Depends(get_tracer),
    x_tomato_chaos: str | None = Header(default=None),
    x_tomato_policy: str | None = Header(default=None),
    x_tomato_cache: str | None = Header(default=None),
):
    request_id = f"req_{uuid.uuid4().hex[:20]}"
    trace = RequestTrace(request_id, auth.team_id, auth.key_id, stream=body.stream)
    try:
        return await _handle(
            body, auth, registry, settings, res, limits, cache, tracer, trace, request_id,
            x_tomato_chaos, x_tomato_policy, x_tomato_cache,
        )
    except GatewayError as exc:
        trace.status, trace.error_code = exc.status_code, exc.code
        tracer.emit(trace)
        raise
    except Exception:
        trace.status, trace.error_code = 500, "internal_error"
        tracer.emit(trace)
        raise


async def _handle(
    body, auth, registry, settings, res, limits, cache, tracer, trace, request_id,
    x_tomato_chaos, x_tomato_policy, x_tomato_cache,
):
    # 1. Admission control: cheapest checks first.
    await limits.rate.check(auth.key_id, auth.rpm)

    policy = auth.routing_policy
    if x_tomato_policy:
        if x_tomato_policy not in POLICIES:
            raise GatewayError(
                400, "invalid_policy", f"X-Tomato-Policy must be one of {list(POLICIES)}."
            )
        policy = x_tomato_policy

    # 1b. Registry prompt: resolve the pinned or active version NOW (so a promote takes effect
    # on the very next request) and render it in front of the caller's own messages.
    raw_messages, prompt_header = body.messages, {}
    ref = body.prompt_ref()
    if ref is not None:
        prompt_name, pinned, variables = ref
        if pinned is not None and (isinstance(pinned, bool) or not isinstance(pinned, int)):
            raise GatewayError(400, "invalid_prompt_version", "tomato.version must be an integer.")
        found = await prompt_registry.get_version(auth.team_id, prompt_name, pinned)
        raw_messages = prompt_registry.render(found.messages, variables) + body.messages
        prompt_header = {"X-Tomato-Prompt": f"{found.name}@{found.version}"}

    # 2. Guardrails on the way in. They see the RENDERED text, variable values included.
    blocked = find_blocked_topic(raw_messages, auth.blocked_topics)
    if blocked:
        raise GatewayError(
            400,
            "blocked_topic",
            f"This request touches a topic your team has blocked: '{blocked.topic}'.",
            extra={"topic": blocked.topic},
        )
    messages, pii_counts = redact_messages(raw_messages)
    trace.pii_redacted = sum(pii_counts.values())
    if pii_counts:
        # Counts by type only: the values must never reach a log line.
        logger.info("request %s: redacted PII before provider: %s", request_id, dict(pii_counts))
    spec = schema_guard.parse_response_format(body.response_format)
    if spec is not None:
        messages = schema_guard.with_instruction(messages, spec)

    payload = body.upstream_payload(settings.default_max_tokens)
    payload["messages"] = messages
    payload.pop("response_format", None)  # the gateway enforces it itself (see guardrails/schema.py)

    # 3. Routing.
    measured = await res.latency.get_all() if policy == "fastest" else None
    candidates = plan_candidates(
        registry.catalog,
        set(registry.providers),
        body.model,
        policy,
        needs_tools=bool(body.tools),
        measured_latency_ms=measured,
    )
    if not candidates:
        raise GatewayError(503, "no_provider_available", "No provider can serve this request.", "api_error")
    chaos = _parse_chaos(x_tomato_chaos, settings, registry)

    # 4. Budget: reserve the worst case now, settle with the real usage afterwards.
    est_inr, est_tokens = _estimate(payload, candidates, repair_possible=spec is not None)
    reservation = await limits.budget.reserve(auth, est_inr, est_tokens)
    billing = RequestBilling(
        limits.budget, reservation, auth, request_id, _estimate_prompt_tokens(payload)
    )
    extra_headers = {**_pii_header(pii_counts), **prompt_header}

    # 4b. Semantic cache. The reservation above is released on a hit, so a team whose
    # budget is already exhausted is refused even when its answer is cached.
    query = last_user_text(payload["messages"])
    cache_on = settings.cache_enabled and auth.cache_enabled
    bypass = (x_tomato_cache or "").strip().lower() == "bypass" or chaos is not None or bool(body.tools) or query is None
    scope = make_scope(body.model, payload) if cache_on and not bypass else None
    trace.cache = "off" if not cache_on else ("bypass" if bypass else "miss")
    if scope is not None:
        try:
            hit = await cache.lookup(auth.team_id, scope, query, auth.cache_threshold)
        except Exception:
            logger.warning("cache lookup failed; treating as a miss", exc_info=True)
            hit = None
        hit_model = resolve_model(registry.catalog, hit.model_id) if hit else None
        if hit and hit_model:
            response = copy.deepcopy(hit.response)
            response["id"], response["created"] = f"chatcmpl-cache-{uuid.uuid4().hex[:16]}", int(time.time())
            billing.mark_cache_hit(hit_model)
            await billing.finish()
            trace.cache, trace.status = "hit", 200
            trace.provider, trace.model, trace.attempts = hit_model.provider, hit_model.id, 0
            trace.overhead_ms = trace.elapsed_ms()
            tracer.emit(trace)
            cache_headers = {
                **extra_headers,
                "X-Tomato-Cache": "hit",
                "X-Tomato-Cache-Similarity": f"{hit.similarity:.4f}",
            }
            hit_attempt = Attempt(hit_model, attempts=0)
            if not body.stream:
                return JSONResponse(response, headers=_headers(request_id, hit_attempt, cache_headers))
            chunks = _synthesize_stream(response, body.wants_usage_in_stream())

            async def replay_hit():
                for c in chunks:
                    yield _sse(c)
                yield _sse("[DONE]")

            return StreamingResponse(
                replay_hit(),
                media_type="text/event-stream",
                headers={**_headers(request_id, hit_attempt, cache_headers), "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
    if trace.cache == "miss":
        extra_headers["X-Tomato-Cache"] = "miss"

    def store_in_cache(response: dict, model_id: str) -> None:
        if scope is not None and _cacheable(response):
            spawn(cache.store(auth.team_id, scope, query, copy.deepcopy(response), model_id, auth.cache_ttl_s))

    # 5a. Non-streaming (and streaming with a schema, which must be validated whole).
    if not body.stream or spec is not None:
        try:
            repaired = False
            if spec is not None:
                response, attempt, repaired = await run_structured(
                    registry, candidates, payload, chaos, res, spec, billing
                )
            else:
                response, attempt = await run_completion(registry, candidates, payload, chaos, res)
                billing.add_call(
                    attempt.model,
                    response.get("usage"),
                    len((response["choices"][0]["message"].get("content") or "")),
                    attempt.waited_ms,
                )
            if settings.redact_output:
                _redact_reply(response, spec)
        except GatewayError:
            await billing.finish()  # settles if a provider call consumed tokens, else releases
            raise
        except BaseException:
            billing.finish_in_background()
            raise

        await billing.finish()
        store_in_cache(response, attempt.model.id)
        _fill_trace(trace, attempt, billing, trace.elapsed_ms())
        trace.status, trace.schema_repair = 200, repaired
        tracer.emit(trace)
        prompt, completion, cost = billing.totals()
        extra_headers.update(
            {"X-Tomato-Tokens": str(prompt + completion), "X-Tomato-Cost-Inr": f"{cost / MICRO:.6f}"}
        )
        if repaired:
            extra_headers["X-Tomato-Schema-Repair"] = "1"
        if not body.stream:
            return JSONResponse(response, headers=_headers(request_id, attempt, extra_headers))
        chunks = _synthesize_stream(response, body.wants_usage_in_stream())

        async def replay():
            for c in chunks:
                yield _sse(c)
            yield _sse("[DONE]")

        return StreamingResponse(
            replay(),
            media_type="text/event-stream",
            headers={**_headers(request_id, attempt, extra_headers), "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # 5b. Streaming without a schema: pass chunks through as they arrive.
    try:
        first, rest, attempt = await open_stream(registry, candidates, payload, chaos, res)
    except GatewayError:
        await billing.finish()
        raise
    except BaseException:
        billing.finish_in_background()
        raise

    trace.ttfb_ms = trace.elapsed_ms()
    trace.overhead_ms = max(trace.ttfb_ms - attempt.waited_ms, 0.0)  # time to first chunk, minus provider time
    forward_usage = body.wants_usage_in_stream()
    redactor = StreamRedactor() if settings.redact_output else None

    async def generate():
        state: dict = {"chars": 0, "text": "", "finish": None}
        clean_end = False
        try:
            async for chunk in _chain(first, rest):
                if _emit(chunk, forward_usage, state) is False:
                    continue
                for out in redactor.feed(chunk) if redactor else [chunk]:
                    state["text"] += _content_of(out)
                    yield _sse(out)
            if redactor:
                for out in redactor.flush():
                    state["text"] += _content_of(out)
                    yield _sse(out)
            clean_end = True
            yield _sse("[DONE]")
        except ProviderError as exc:
            # The stream already started, so we cannot switch providers. Tell the
            # client explicitly instead of silently truncating, and let the breaker
            # know the provider broke a stream.
            spawn(res.breaker.record_failure(attempt.model.provider, False))
            if redactor:
                for out in redactor.flush():
                    yield _sse(out)
            yield _sse(error_body(exc.message, "api_error", "provider_stream_error"))
            yield _sse("[DONE]")
        finally:
            await rest.aclose()
            # Settle with whatever was consumed, also when the client disconnected.
            billing.add_call(attempt.model, state.get("usage"), state["chars"], attempt.waited_ms)
            billing.finish_in_background()
            if clean_end:
                store_in_cache(
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}", "object": "chat.completion",
                        "created": int(time.time()), "model": attempt.model.id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": state["text"]},
                                     "finish_reason": state["finish"]}],
                        "usage": state.get("usage"),
                    },
                    attempt.model.id,
                )
            prompt, completion, cost = billing.totals()
            trace.provider, trace.model, trace.attempts = attempt.model.provider, attempt.model.id, attempt.attempts
            trace.prompt_tokens, trace.completion_tokens, trace.cost_micro_inr = prompt, completion, cost
            trace.status = 200
            tracer.emit(trace)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            **_headers(request_id, attempt, extra_headers),
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _chain(first: dict, rest):
    yield first
    async for chunk in rest:
        yield chunk


def _emit(chunk: dict, forward_usage: bool, state: dict) -> bool:
    """Track usage and output size; return whether the chunk should go to the client."""
    if chunk.get("usage"):
        state["usage"] = chunk["usage"]
    for choice in chunk.get("choices") or []:
        if choice.get("finish_reason"):
            state["finish"] = choice["finish_reason"]
        delta = choice.get("delta") or {}
        state["chars"] += len(delta.get("content") or "")
        for call in delta.get("tool_calls") or []:
            state["chars"] += len((call.get("function") or {}).get("arguments") or "")
    is_usage_only = not chunk.get("choices") and chunk.get("usage")
    return bool(forward_usage or not is_usage_only)
