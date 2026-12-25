from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

VALID_ROLES = {"system", "developer", "user", "assistant", "tool"}


class ChatRequest(BaseModel):
    """OpenAI chat-completions request. Unknown fields (top_p, stop, seed, ...) are
    accepted and forwarded upstream untouched."""

    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: list[dict[str, Any]] = []
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, gt=0)
    response_format: dict[str, Any] | None = None
    # Tomato extension (prompt registry, Day 5). Never forwarded upstream.
    tomato: dict[str, Any] | None = None

    @field_validator("messages")
    @classmethod
    def _messages_have_valid_roles(cls, messages: list[dict[str, Any]]):
        for i, message in enumerate(messages):
            if message.get("role") not in VALID_ROLES:
                raise ValueError(f"messages[{i}].role must be one of {sorted(VALID_ROLES)}")
        return messages

    @model_validator(mode="after")
    def _needs_messages_or_prompt(self):
        # Messages may be empty only when a registry prompt supplies them all.
        if not self.messages and not (self.tomato or {}).get("prompt"):
            raise ValueError("messages must contain at least one message")
        return self

    def prompt_ref(self) -> tuple[str, int | None, dict] | None:
        """(name, pinned version or None, variables) when the request uses a registry prompt."""
        ref = self.tomato or {}
        name = ref.get("prompt")
        if not name:
            return None
        return str(name), ref.get("version"), ref.get("variables") or {}

    def wants_usage_in_stream(self) -> bool:
        return bool((self.stream_options or {}).get("include_usage"))

    def upstream_payload(self, default_max_tokens: int) -> dict[str, Any]:
        """Body to send to a provider (model is filled in per attempt)."""
        payload = self.model_dump(exclude_none=True, exclude={"model", "tomato", "stream_options"})
        payload.setdefault("max_tokens", default_max_tokens)
        return payload
