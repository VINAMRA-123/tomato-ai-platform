"""PII redaction for Indian identifiers: phone, email, Aadhaar, PAN.

Why regexes and not an ML model: these four identifiers have rigid formats, a regex
is deterministic, testable, costs microseconds on the hot path, and is easy to explain.
The price is that it only finds *formatted* identifiers (not "my number is nine eight
seven ..." spelled out in words).

Detection runs on a digit-normalised copy of the text. Devanagari (०-९), Arabic-Indic
and fullwidth digits are mapped 1:1 to ASCII, so every match position is valid in the
ORIGINAL text and the replacement is applied there. That is how Hindi PII such as
"मेरा नंबर ९८७६५४३२१०" gets caught.

Matches from all patterns are collected, then overlaps are resolved: earliest start
wins, then the longest, then pattern priority. So "+91 98765 43210" is one [PHONE],
not a phone plus a stray Aadhaar-looking fragment.

Tokens only ever carry the type, never part of the value, and callers get counts, not
values, so nothing here can leak PII into logs.
"""

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# --------------------------------------------------------------- normalisation
_EXTRA = {"＋": "+", "－": "-", "＠": "@", "．": "."}


def _normalise_char(ch: str) -> str:
    if ch.isascii():
        return ch
    if ch in _EXTRA:
        return _EXTRA[ch]
    if ch.isdecimal():
        return str(unicodedata.decimal(ch))
    return ch


def normalise(text: str) -> str:
    """Same length as `text`; non-ASCII digits become ASCII so patterns can see them."""
    if text.isascii():
        return text
    return "".join(_normalise_char(c) for c in text)


# ------------------------------------------------------------------- patterns
_PHONE_BODY = r"(?:[6-9][0-9]{9}|[6-9][0-9]{4}[ -][0-9]{5}|[6-9][0-9]{2}[ -][0-9]{3}[ -][0-9]{4})"

# (type, priority, compiled regex). Lower priority number wins ties.
_PATTERNS: list[tuple[str, int, re.Pattern]] = [
    (
        "EMAIL",
        0,
        re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}"),
    ),
    (
        "PHONE",
        1,
        re.compile(
            r"(?<![0-9])(?:(?:\+|00)91[ -]?|91[ -]?|0)?" + _PHONE_BODY + r"(?![0-9])"
        ),
    ),
    (
        "AADHAAR",
        2,
        # The extra look-arounds stop it biting a 12-digit slice out of a longer grouped
        # number such as a 16-digit card "4111 1111 1111 1111".
        re.compile(
            r"(?<![0-9])(?<![0-9][ -])[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}(?![ -]?[0-9])"
        ),
    ),
    (
        "PAN",
        3,
        re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])"),
    ),
]


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str


def find_spans(text: str) -> list[Span]:
    """Non-overlapping PII spans in `text`, in order."""
    if not text:
        return []
    norm = normalise(text)
    found: list[tuple[int, int, int, str, int]] = []  # start, -length, priority, kind, end
    for kind, priority, pattern in _PATTERNS:
        for m in pattern.finditer(norm):
            found.append((m.start(), m.start() - m.end(), priority, kind, m.end()))
    found.sort(key=lambda f: f[:3])  # earliest start, then longest, then priority
    spans: list[Span] = []
    last_end = -1
    for start, _neg_len, _priority, kind, end in found:
        if start >= last_end:
            spans.append(Span(start, end, kind))
            last_end = end
    return spans


def redact_text(text: str) -> tuple[str, Counter]:
    """Replace PII with [PHONE]/[EMAIL]/[AADHAAR]/[PAN]. Returns (text, counts by type)."""
    spans = find_spans(text)
    if not spans:
        return text, Counter()
    out: list[str] = []
    cursor = 0
    counts: Counter = Counter()
    for span in spans:
        out.append(text[cursor : span.start])
        out.append(f"[{span.kind}]")
        counts[span.kind] += 1
        cursor = span.end
    out.append(text[cursor:])
    return "".join(out), counts


def redact_str(text: str) -> str:
    """Convenience for logging: just the redacted string."""
    return redact_text(text)[0]


# ------------------------------------------------------------ structured data
def redact_json_value(value: Any, counts: Counter, numbers: bool = True) -> Any:
    """Redact string leaves of parsed JSON. With `numbers`, a bare number that is itself
    PII becomes the token as a *string*, which keeps the document valid JSON."""
    if isinstance(value, str):
        new, c = redact_text(value)
        counts.update(c)
        return new
    if isinstance(value, bool) or value is None:
        return value
    if numbers and isinstance(value, (int, float)):
        new, c = redact_text(str(value))
        if c:
            counts.update(c)
            return new
        return value
    if isinstance(value, list):
        return [redact_json_value(v, counts, numbers) for v in value]
    if isinstance(value, dict):
        return {k: redact_json_value(v, counts, numbers) for k, v in value.items()}
    return value


def _redact_arguments(arguments: Any, counts: Counter) -> Any:
    if not isinstance(arguments, str):
        return arguments
    try:
        parsed = json.loads(arguments)
    except ValueError:
        new, c = redact_text(arguments)
        counts.update(c)
        return new
    before = sum(counts.values())
    redacted = redact_json_value(parsed, counts)
    if sum(counts.values()) == before:
        return arguments  # untouched: keep the exact original bytes
    return json.dumps(redacted, ensure_ascii=False)


def _redact_content(content: Any, counts: Counter) -> Any:
    if isinstance(content, str):
        new, c = redact_text(content)
        counts.update(c)
        return new
    if isinstance(content, list):  # multimodal parts: [{"type":"text","text":...}, ...]
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                new, c = redact_text(part["text"])
                counts.update(c)
                part = {**part, "text": new}
            parts.append(part)
        return parts
    return content


def redact_messages(messages: Iterable[dict]) -> tuple[list[dict], Counter]:
    """Redact every message the provider will see. Inputs are not mutated."""
    counts: Counter = Counter()
    out: list[dict] = []
    for message in messages:
        message = dict(message)
        if "content" in message:
            message["content"] = _redact_content(message["content"], counts)
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            new_calls = []
            for call in calls:
                if isinstance(call, dict) and isinstance(call.get("function"), dict):
                    fn = dict(call["function"])
                    fn["arguments"] = _redact_arguments(fn.get("arguments"), counts)
                    call = {**call, "function": fn}
                new_calls.append(call)
            message["tool_calls"] = new_calls
        out.append(message)
    return out, counts


def redact_response(response: dict) -> Counter:
    """Redact assistant text in a non-streaming response, in place.

    Tool-call arguments are left alone on purpose: they are machine-readable and the
    model only saw redacted input anyway.
    """
    counts: Counter = Counter()
    for choice in response.get("choices", []):
        message = choice.get("message") or {}
        if isinstance(message.get("content"), str):
            message["content"], c = redact_text(message["content"])
            counts.update(c)
    return counts


# ------------------------------------------------------------------ streaming
class StreamRedactor:
    """Redacts assistant text in an SSE stream where a number can arrive split across
    chunks ("98765" + "43210").

    Text is buffered per choice and only the part that cannot belong to a still-
    unfinished match is released. Two rules decide what is safe:
      * keep the last HOLD characters back (the longest whitespace-containing match,
        "+91 98765 43210", is far shorter than that);
      * cut only just after whitespace, so a whitespace-free token such as a long
        email address is never split, and never inside a match that is already visible.
    The result is identical to redacting the full text at once (property-tested for
    every split position).
    """

    HOLD = 40
    MAX_UNBROKEN = 1000  # a single whitespace-free run longer than this is cut anyway

    def __init__(self) -> None:
        self._buf: dict[int, str] = {}
        self._base: dict | None = None
        self.counts: Counter = Counter()

    # -- internals
    def _safe_cut(self, text: str) -> int:
        if len(text) <= self.HOLD:
            return 0
        cut = len(text) - self.HOLD
        ws = max((text.rfind(c, 0, cut) for c in (" ", "\n", "\t", "\r")), default=-1)
        if ws >= 0:
            cut = ws + 1
        elif len(text) <= self.MAX_UNBROKEN:
            return 0
        for span in find_spans(text):
            if span.start < cut < span.end:
                cut = span.start
                break
        return cut

    def _take(self, index: int, final: bool) -> str:
        text = self._buf.get(index, "")
        if not text:
            return ""
        cut = len(text) if final else self._safe_cut(text)
        head, self._buf[index] = text[:cut], text[cut:]
        redacted, counts = redact_text(head)
        self.counts.update(counts)
        return redacted

    def _content_chunk(self, index: int, text: str) -> dict:
        base = {k: v for k, v in (self._base or {}).items() if k not in ("choices", "usage")}
        return {**base, "choices": [{"index": index, "delta": {"content": text}, "finish_reason": None}]}

    # -- public
    def feed(self, chunk: dict) -> list[dict]:
        """Return the chunk(s) to forward for one upstream chunk (possibly none)."""
        self._base = chunk
        choices = chunk.get("choices") or []
        if not choices:
            return [chunk]  # usage-only chunk
        new_choices = []
        keep = bool(chunk.get("usage"))
        for choice in choices:
            index = choice.get("index", 0)
            delta = dict(choice.get("delta") or {})
            finishing = choice.get("finish_reason") is not None
            incoming = delta.get("content")
            buffered = isinstance(incoming, str) and incoming != ""
            if buffered:
                self._buf[index] = self._buf.get(index, "") + incoming
                delta["content"] = self._take(index, final=False)
            if finishing:
                delta["content"] = (delta.get("content") or "") + self._take(index, final=True)
                if delta["content"] == "" and not buffered and incoming is None:
                    delta.pop("content")
            if buffered and delta["content"] == "":
                delta.pop("content")  # everything is being held back for now
            if finishing or delta:
                keep = True
            new_choices.append({**choice, "delta": delta})
        return [{**chunk, "choices": new_choices}] if keep else []

    def flush(self) -> list[dict]:
        """Release anything still held (stream ended without a finish chunk)."""
        out = []
        for index in sorted(self._buf):
            tail = self._take(index, final=True)
            if tail:
                out.append(self._content_chunk(index, tail))
        return out
