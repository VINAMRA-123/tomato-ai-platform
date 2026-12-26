from dataclasses import dataclass

import httpx

from app.core.config import Settings
from app.providers.base import Provider
from app.providers.catalog import ModelInfo, build_catalog
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.mock import MockProvider


@dataclass
class ProviderRegistry:
    providers: dict[str, Provider]
    catalog: list[ModelInfo]
    client: httpx.AsyncClient | None = None

    def public_provider_names(self) -> list[str]:
        """Provider names that real clients (and the chaos header) can use."""
        return [name for name, p in self.providers.items() if not p.hidden]

    async def aclose(self) -> None:
        for provider in self.providers.values():
            await provider.aclose()
        if self.client is not None:
            await self.client.aclose()


def build_registry(settings: Settings) -> ProviderRegistry:
    client = httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=settings.provider_connect_timeout_seconds,
            read=settings.request_timeout_seconds,
            write=10.0,
            pool=5.0,
        ),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )
    providers: dict[str, Provider] = {
        "groq": GroqProvider(settings.groq_base_url, settings.groq_api_key.get_secret_value(), client),
        "gemini": GeminiProvider(
            settings.gemini_base_url, settings.gemini_api_key.get_secret_value(), client
        ),
    }
    if settings.enable_mock_provider:
        providers["mock"] = MockProvider(settings.mock_latency_ms)
    return ProviderRegistry(providers=providers, catalog=build_catalog(settings), client=client)
