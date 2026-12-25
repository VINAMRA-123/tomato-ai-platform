"""Turns (requested model, team policy, request features) into an ordered attempt list.

Ordering by policy + capability filtering. `fastest` uses measured latency (EWMA kept
by app/services/latency.py) and falls back to the static hint for models we have not
measured yet. Circuit-breaker filtering happens at call time in services/completion.py,
because breaker state changes between planning and calling.
"""

from app.providers.catalog import ModelInfo, resolve_model

POLICIES = ("cheapest", "fastest", "best_quality")


def plan_candidates(
    catalog: list[ModelInfo],
    available_providers: set[str],
    requested_model: str | None,
    policy: str,
    needs_tools: bool,
    measured_latency_ms: dict[str, float] | None = None,
) -> list[ModelInfo]:
    if policy not in POLICIES:
        policy = "cheapest"

    pinned = resolve_model(catalog, requested_model)
    if pinned is not None and pinned.hidden:
        # An explicitly requested hidden model (mock) is served alone, with no fallback.
        return [pinned] if pinned.provider in available_providers else []

    models = [
        m
        for m in catalog
        if not m.hidden
        and m.provider in available_providers
        and (m.supports_tools or not needs_tools)
    ]

    measured = measured_latency_ms or {}

    def latency(m: ModelInfo) -> float:
        # Observed EWMA when we have one, otherwise the static hint.
        return measured.get(m.id, m.latency_hint_ms)

    sort_keys = {
        "cheapest": lambda m: (m.blended_price, m.quality_rank),
        "fastest": lambda m: (latency(m), m.quality_rank),
        "best_quality": lambda m: (m.quality_rank, m.blended_price),
    }
    ordered = sorted(models, key=sort_keys[policy])

    if pinned is not None and pinned in ordered:
        ordered.remove(pinned)
        ordered.insert(0, pinned)
    return ordered
