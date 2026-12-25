"""Model catalog: what the gateway can route to, and what each model costs.

Prices are *list prices* in USD per million tokens, converted to INR with
settings.usd_inr. Free-tier usage costs nothing in reality, but accounting at
list price is what a team would pay in production. Verify the numbers against
each provider's pricing page before quoting them anywhere.
"""

from dataclasses import dataclass

from app.core.config import Settings


@dataclass(frozen=True)
class ModelInfo:
    id: str  # public name, e.g. "groq/llama-3.3-70b-versatile"
    provider: str
    upstream_name: str
    price_in_inr_per_mtok: float
    price_out_inr_per_mtok: float
    quality_rank: int  # 1 = best
    latency_hint_ms: int  # static guess until Day 2 adds measured latency
    supports_tools: bool = True
    hidden: bool = False

    @property
    def blended_price(self) -> float:
        return self.price_in_inr_per_mtok + self.price_out_inr_per_mtok


def build_catalog(settings: Settings) -> list[ModelInfo]:
    fx = settings.usd_inr
    catalog = [
        ModelInfo(
            id=f"groq/{settings.groq_model}",
            provider="groq",
            upstream_name=settings.groq_model,
            price_in_inr_per_mtok=0.59 * fx,
            price_out_inr_per_mtok=0.79 * fx,
            quality_rank=2,
            latency_hint_ms=300,
        ),
        ModelInfo(
            id=f"gemini/{settings.gemini_model}",
            provider="gemini",
            upstream_name=settings.gemini_model,
            price_in_inr_per_mtok=0.30 * fx,
            price_out_inr_per_mtok=2.50 * fx,
            quality_rank=1,
            latency_hint_ms=700,
        ),
    ]
    if settings.enable_mock_provider:
        catalog.append(
            ModelInfo(
                id="mock/echo",
                provider="mock",
                upstream_name="echo",
                # Non-zero on purpose: tests and load tests need spend to accumulate.
                price_in_inr_per_mtok=50.0,
                price_out_inr_per_mtok=100.0,
                quality_rank=99,
                latency_hint_ms=1,
                hidden=True,
            )
        )
    return catalog


def resolve_model(catalog: list[ModelInfo], requested: str | None) -> ModelInfo | None:
    """Return the catalog entry for an explicit model name, or None if unknown.

    Accepts "provider/model" and the bare upstream name. Anything else ("auto",
    "gpt-4o", typos) is unknown and is routed by the team's policy instead.
    """
    if not requested:
        return None
    for model in catalog:
        if requested in (model.id, model.upstream_name):
            return model
    return None
