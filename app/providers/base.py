"""Provider abstraction.

The gateway only ever talks to the `Provider` interface and the `ProviderError`
hierarchy below. Adding a third provider means writing one subclass; nothing in
routing, fallback or the HTTP layer changes.

Requests and responses use the OpenAI chat-completions JSON shape as the common
dialect (a dict), because that is the gateway's public contract too. Adapters are
responsible for turning each upstream's quirks into that shape.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


class ProviderError(Exception):
    """Base class for every failure that comes from an upstream provider.

    `fallback_ok` tells the router whether trying a different provider could help.
    """

    fallback_ok = True
    # Whether retrying the SAME provider (after a short backoff) is worthwhile.
    retry_same = False
    kind = "provider_error"

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after

    def outcome(self) -> str:
        """Short label recorded in the fallback chain, e.g. '429' or 'timeout'."""
        return str(self.status_code) if self.status_code else self.kind


class ProviderRateLimited(ProviderError):
    kind = "rate_limited"


class ProviderTimeout(ProviderError):
    retry_same = True
    kind = "timeout"


class ProviderUnavailable(ProviderError):
    """5xx responses, connection failures, broken streams."""

    retry_same = True
    kind = "unavailable"


class ChaosFailure(ProviderUnavailable):
    """Synthetic failure injected by the X-Tomato-Chaos header. Counts toward the
    circuit breaker (so the breaker can be demonstrated) but is never retried."""

    retry_same = False
    kind = "chaos"


class ProviderAuthError(ProviderError):
    """Our key for this provider is rejected: a config problem, but another provider may work."""

    kind = "auth_error"


class ProviderBadRequest(ProviderError):
    """The request itself is invalid; another provider would reject it too."""

    fallback_ok = False
    kind = "bad_request"


class Provider(ABC):
    name: str
    # Hidden providers (the mock) are never listed or chosen automatically.
    hidden: bool = False

    @abstractmethod
    async def complete(self, payload: dict) -> dict:
        """Non-streaming chat completion. `payload["model"]` is the upstream model name."""

    @abstractmethod
    def stream(self, payload: dict) -> AsyncIterator[dict]:
        """Streaming chat completion yielding OpenAI `chat.completion.chunk` dicts.

        Errors raised before the first chunk is yielded are safe to fall back from.
        """

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None
