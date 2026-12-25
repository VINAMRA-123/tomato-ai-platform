"""Executes a planned request against providers: breaker gating, retries, fallback.

Per request, candidates are tried in policy order:
  1. Ask the circuit breaker. 'deny' -> skip this provider; 'probe' -> we are the one
     half-open probe request for it.
  2. Call the provider (streaming: wait for the FIRST chunk, with a first-byte timeout).
  3. On failure record it in the breaker, then
       * 429 / auth errors / chaos        -> move to the next provider immediately;
       * 5xx / timeout / connection error -> retry the same provider once after a
                                            jittered, exponentially growing backoff,
                                            then move on.
  4. Stop after `max_attempts` provider calls in total.
If every candidate was refused by an open breaker, the least-recently-opened provider
is tried anyway rather than failing without trying.

Streaming rule: nothing is sent to the client before a first chunk exists, so all of
the above can happen invisibly. After the first chunk the provider is fixed; a later
failure ends the stream with an error event (see the route), never a silent switch.
"""

import asyncio
import random
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.core.background import spawn
from app.core.errors import GatewayError
from app.providers.base import (
    ChaosFailure,
    ProviderBadRequest,
    ProviderError,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.providers.catalog import ModelInfo
from app.providers.registry import ProviderRegistry
from app.services.resilience import Resilience


@dataclass
class Attempt:
    model: ModelInfo
    chain: list[dict] = field(default_factory=list)  # failed/skipped tries before success
    attempts: int = 1  # provider calls made, including the successful one
    is_probe: bool = False
    waited_ms: float = 0.0  # time spent inside provider calls and retry backoff


def _entry(model: ModelInfo, outcome: str) -> dict:
    return {"provider": model.provider, "model": model.id, "outcome": outcome}


def _all_failed(chain: list[dict], errors: list[ProviderError]) -> GatewayError:
    summary = ", ".join(f"{e['provider']}={e['outcome']}" for e in chain) or "no candidates"
    if errors and all(isinstance(e, ProviderRateLimited) for e in errors):
        retry_after = max((e.retry_after or 1.0) for e in errors)
        return GatewayError(
            429,
            "provider_rate_limited",
            f"All providers are rate limited ({summary}).",
            "rate_limit_error",
            headers={"Retry-After": str(int(retry_after) or 1)},
        )
    return GatewayError(503, "all_providers_failed", f"All providers failed ({summary}).", "api_error")


def _bad_request(exc: ProviderBadRequest) -> GatewayError:
    return GatewayError(
        exc.status_code or 400, "upstream_rejected_request", exc.message, "invalid_request_error"
    )


def _backoff_seconds(base_ms: int, retry_number: int) -> float:
    return base_ms * (2 ** (retry_number - 1)) / 1000 * random.uniform(0.5, 1.0)


async def _safe_aclose(agen) -> None:
    try:
        await agen.aclose()
    except Exception:
        pass


async def _invoke(registry, model, payload, chaos_provider, stream, res: Resilience):
    """One provider call. Returns the response dict, or (first_chunk, rest) for streams."""
    if model.provider == chaos_provider:
        raise ChaosFailure(model.provider, "failure injected by X-Tomato-Chaos")
    provider = registry.providers[model.provider]
    body = {**payload, "model": model.upstream_name}

    if not stream:
        try:
            async with asyncio.timeout(res.config.total_timeout_s):
                return await provider.complete(body)
        except TimeoutError as exc:
            raise ProviderTimeout(model.provider, "request timed out") from exc

    upstream = provider.stream({**body, "stream_options": {"include_usage": True}})
    try:
        async with asyncio.timeout(res.config.first_byte_timeout_s):
            first = await upstream.__anext__()
    except StopAsyncIteration:
        await _safe_aclose(upstream)
        raise ProviderUnavailable(model.provider, "provider returned an empty stream") from None
    except TimeoutError as exc:
        await _safe_aclose(upstream)
        raise ProviderTimeout(model.provider, "no first chunk before the deadline") from exc
    except BaseException:
        await _safe_aclose(upstream)
        raise
    return first, upstream


async def _execute(registry, candidates, payload, chaos_provider, stream, res: Resilience):
    cfg = res.config
    chain: list[dict] = []
    errors: list[ProviderError] = []
    denied: list[ModelInfo] = []
    attempts = 0
    retries = 0
    waited_ms = 0.0

    async def succeeded(model, result, started, is_probe):
        if is_probe:
            await res.breaker.record_success(model.provider, True)
        spawn(res.latency.record(model.id, (time.perf_counter() - started) * 1000))
        info = Attempt(model, chain, attempts, is_probe, waited_ms)
        if stream:
            first, rest = result
            first["model"] = model.id
            return first, rest, info
        result["model"] = model.id
        return result, info

    for model in candidates:
        if attempts >= cfg.max_attempts:
            break
        verdict = await res.breaker.allow(model.provider)
        if verdict == "deny":
            chain.append(_entry(model, "circuit_open"))
            denied.append(model)
            continue
        is_probe = verdict == "probe"
        tries_here = 0

        while attempts < cfg.max_attempts:
            attempts += 1
            tries_here += 1
            started = time.perf_counter()
            try:
                try:
                    result = await _invoke(registry, model, payload, chaos_provider, stream, res)
                finally:
                    waited_ms += (time.perf_counter() - started) * 1000
            except ProviderBadRequest as exc:
                if is_probe:  # it answered, so the provider itself is healthy
                    await res.breaker.record_success(model.provider, True)
                raise _bad_request(exc) from exc
            except ProviderError as exc:
                outcome = await res.breaker.record_failure(model.provider, is_probe)
                chain.append(_entry(model, exc.outcome()))
                errors.append(exc)
                can_retry = (
                    exc.retry_same
                    and tries_here == 1
                    and not is_probe
                    and outcome not in ("opened", "reopened")
                    and attempts < cfg.max_attempts
                )
                if can_retry:
                    retries += 1
                    pause = _backoff_seconds(cfg.retry_backoff_base_ms, retries)
                    waited_ms += pause * 1000
                    await asyncio.sleep(pause)
                    continue
                break
            return await succeeded(model, result, started, is_probe)

    if attempts == 0 and denied:
        # Every provider is circuit-open. Better to try the one that has been open the
        # longest than to fail without trying at all.
        opened = [(await res.breaker.snapshot(m.provider)).get("open_until_ms") or 0 for m in denied]
        model = denied[opened.index(min(opened))]
        attempts = 1
        started = time.perf_counter()
        try:
            try:
                result = await _invoke(registry, model, payload, chaos_provider, stream, res)
            finally:
                waited_ms += (time.perf_counter() - started) * 1000
        except ProviderBadRequest as exc:
            raise _bad_request(exc) from exc
        except ProviderError as exc:
            chain.append(_entry(model, exc.outcome()))
            errors.append(exc)
        else:
            return await succeeded(model, result, started, False)

    raise _all_failed(chain, errors)


async def run_completion(
    registry: ProviderRegistry,
    candidates: list[ModelInfo],
    payload: dict,
    chaos_provider: str | None,
    res: Resilience,
) -> tuple[dict, Attempt]:
    return await _execute(registry, candidates, payload, chaos_provider, False, res)


async def open_stream(
    registry: ProviderRegistry,
    candidates: list[ModelInfo],
    payload: dict,
    chaos_provider: str | None,
    res: Resilience,
) -> tuple[dict, AsyncIterator[dict], Attempt]:
    """Return (first_chunk, remaining_chunks, attempt) once some provider has produced
    its first chunk. The caller owns closing `remaining_chunks`."""
    return await _execute(registry, candidates, payload, chaos_provider, True, res)
