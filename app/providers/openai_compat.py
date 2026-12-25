"""Adapter for any upstream that speaks the OpenAI chat-completions dialect.

Groq and Gemini both expose such an endpoint, so one well-tested implementation
serves both; the subclasses only differ in name and defaults.
"""

import json
from collections.abc import AsyncIterator

import httpx

from app.providers.base import (
    Provider,
    ProviderAuthError,
    ProviderBadRequest,
    ProviderError,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)
from app.providers.normalize import StreamNormalizer, normalize_response


def _error_message(body: bytes | str) -> str:
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else body
    try:
        data = json.loads(text)
        if isinstance(data, list) and data:  # Gemini sometimes wraps errors in a list
            data = data[0]
        if isinstance(data, dict):
            err = data.get("error", data)
            if isinstance(err, dict):
                return str(err.get("message") or err)[:300]
            return str(err)[:300]
    except ValueError:
        pass
    return text[:300] or "empty error body"


def _retry_after(headers: httpx.Headers) -> float | None:
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class OpenAICompatProvider(Provider):
    def __init__(self, name: str, base_url: str, api_key: str, client: httpx.AsyncClient):
        self.name = name
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self._client = client

    # -- helpers ---------------------------------------------------------
    def _scrub(self, message: str) -> str:
        """Upstream error bodies occasionally echo credentials; never pass them on."""
        return message.replace(self._api_key, "***") if self._api_key else message

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

    def _raise_for_status(self, status: int, body: bytes, headers: httpx.Headers) -> None:
        if status < 400:
            return
        message = self._scrub(_error_message(body))
        if status == 429:
            raise ProviderRateLimited(self.name, message, status, _retry_after(headers))
        if status in (401, 403):
            raise ProviderAuthError(self.name, message, status)
        if status in (408, 504):
            raise ProviderTimeout(self.name, message, status)
        if status >= 500:
            raise ProviderUnavailable(self.name, message, status)
        raise ProviderBadRequest(self.name, message, status)

    # -- Provider API ----------------------------------------------------
    async def complete(self, payload: dict) -> dict:
        body = {**payload, "stream": False}
        body.pop("stream_options", None)
        try:
            resp = await self._client.post(self._url, json=body, headers=self._headers())
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(self.name, f"timeout: {type(exc).__name__}") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(self.name, f"connection error: {type(exc).__name__}") from exc

        self._raise_for_status(resp.status_code, resp.content, resp.headers)
        try:
            return normalize_response(resp.json())
        except ValueError as exc:
            raise ProviderUnavailable(self.name, "upstream returned invalid JSON") from exc

    async def stream(self, payload: dict) -> AsyncIterator[dict]:
        body = {**payload, "stream": True}
        body.setdefault("stream_options", {"include_usage": True})
        normalize = StreamNormalizer()
        try:
            async with self._client.stream(
                "POST", self._url, json=body, headers=self._headers()
            ) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    self._raise_for_status(resp.status_code, resp.content, resp.headers)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except ValueError as exc:
                        raise ProviderUnavailable(self.name, "malformed stream chunk") from exc
                    if isinstance(chunk, dict) and "error" in chunk:
                        raise ProviderUnavailable(self.name, self._scrub(_error_message(data)))
                    yield normalize(chunk)
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderTimeout(self.name, f"timeout: {type(exc).__name__}") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(self.name, f"stream error: {type(exc).__name__}") from exc
