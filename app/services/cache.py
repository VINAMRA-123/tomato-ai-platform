"""Semantic cache: answer a repeated (or near-repeated) question without calling a model.

The danger of any semantic cache is serving a WRONG answer, so a hit must pass four gates:

  1. Team isolation. Entries are keyed by team; one team can never read another's.
  2. Same scope. Everything about the request EXCEPT the last user message (system
     prompt, earlier turns, model, temperature, max_tokens, response_format, ...) is
     hashed into a `scope`. Only entries with an identical scope are candidates, so the
     only thing allowed to differ "semantically" is the final question.
  3. Similarity >= the team's threshold (default 0.95, deliberately strict).
  4. Discriminator guard. Embeddings are nearly blind to numbers and negation: "refund
     order 1234" and "refund order 5678", or "can I cancel" and "can I not cancel", are
     almost identical vectors. A candidate is rejected unless both messages contain the
     same numbers and the same negation words.

Identical text (after whitespace/case normalisation) takes an exact-match fast path with
no embedding at all. On a miss the embedding is computed in the BACKGROUND while storing,
so a cold cache adds no embedding latency to the request that fills it.

Only redacted text is stored. The index lives in process memory (a dict + a numpy matrix
per bucket); Postgres `cache_entries` is the durable copy used to warm it on startup.
Limits: one gateway process (a second instance would not see the first one's entries
until restart), and a per-team entry cap with oldest-first eviction.
"""

import hashlib
import json
import logging
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import text

from app.core.background import spawn
from app.core.database import get_database_engine
from app.guardrails.topics import tokenize
from app.services.embedder import Embedder

logger = logging.getLogger("tomato.cache")

_NEGATIONS = {
    "not", "no", "never", "none", "nothing", "without", "cannot", "cant", "dont", "doesnt",
    "didnt", "wont", "isnt", "arent", "wasnt", "werent", "shouldnt", "wouldnt", "couldnt",
    "नहीं", "मत", "बिना", "कभी",
}


def normalise_text(text_: str) -> str:
    t = unicodedata.normalize("NFKC", text_).casefold()
    t = re.sub(r"\s+", " ", t).strip()
    return t.rstrip(" ?.!,;:")


def discriminators(text_: str) -> tuple[frozenset[str], bool]:
    """(numbers mentioned, whether it contains a negation). Compared for equality."""
    t = unicodedata.normalize("NFKC", text_).casefold().replace("'", "").replace("’", "")
    digits = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in t)
    numbers = frozenset(re.findall(r"\d+(?:\.\d+)?", digits))
    words = set(tokenize(t))  # Unicode-aware: Hindi words contain combining marks
    return numbers, bool(words & _NEGATIONS)


def text_hash(text_: str) -> str:
    return hashlib.sha256(normalise_text(text_).encode()).hexdigest()


def make_scope(model: str, payload: dict) -> str:
    """Hash of everything that shapes the answer except the last message."""
    params = {k: v for k, v in payload.items() if k not in ("messages", "stream")}
    blob = json.dumps(
        {"model": model, "params": params, "prefix": payload["messages"][:-1]},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def last_user_text(messages: list[dict]) -> str | None:
    """The text the cache keys on, or None if the request is not cacheable
    (the last message must be a user message with text)."""
    if not messages or messages[-1].get("role") != "user":
        return None
    content = messages[-1].get("content")
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        if len(parts) != len(content):  # contains images etc.: do not cache
            return None
        content = "\n".join(parts)
    return content if isinstance(content, str) and content.strip() else None


@dataclass
class CacheEntry:
    id: str
    team_id: str
    scope: str
    embedder: str
    text_hash: str
    query_text: str
    vec: np.ndarray
    response: dict
    model_id: str | None
    created_at: float
    expires_at: float
    numbers: frozenset[str] = field(default_factory=frozenset)
    negated: bool = False


@dataclass(frozen=True)
class CacheHit:
    response: dict
    model_id: str | None
    similarity: float
    exact: bool


class SemanticCache:
    def __init__(self, embedder: Embedder, max_per_team: int = 500, clock=time.time) -> None:
        self.embedder = embedder
        self.max_per_team = max_per_team
        self.clock = clock
        self._buckets: dict[tuple[str, str], list[CacheEntry]] = {}
        self._exact: dict[tuple[str, str, str], CacheEntry] = {}
        self._per_team: dict[str, list[CacheEntry]] = {}  # insertion order = age order
        self._matrix: dict[tuple[str, str], np.ndarray] = {}

    def size(self) -> int:
        return len(self._exact)

    # ----------------------------------------------------------------- lookup
    async def lookup(
        self, team_id: str, scope: str, query: str, threshold: float
    ) -> CacheHit | None:
        now = self.clock()
        key = (team_id, scope)
        bucket = self._buckets.get(key)
        if not bucket:
            return None  # nothing in this scope: skip the embedding entirely

        entry = self._exact.get((team_id, scope, text_hash(query)))
        if entry and entry.expires_at > now and entry.embedder == self.embedder.name:
            return CacheHit(entry.response, entry.model_id, 1.0, True)

        live = [e for e in bucket if e.expires_at > now and e.embedder == self.embedder.name]
        if not live:
            return None
        qvec = await self.embedder.embed(query)
        q_numbers, q_neg = discriminators(query)
        matrix = self._matrix_for(key, live)
        sims = matrix @ qvec
        for idx in np.argsort(-sims):
            sim = float(sims[idx])
            if sim < threshold:
                return None  # sorted: nothing below can pass either
            cand = live[int(idx)]
            if cand.numbers == q_numbers and cand.negated == q_neg:
                return CacheHit(cand.response, cand.model_id, sim, False)
        return None

    def _matrix_for(self, key, live: list[CacheEntry]) -> np.ndarray:
        cached = self._matrix.get(key)
        if cached is None or cached.shape[0] != len(live):
            cached = np.vstack([e.vec for e in live])
            self._matrix[key] = cached
        return cached

    # ------------------------------------------------------------------ store
    async def store(
        self,
        team_id: str,
        scope: str,
        query: str,
        response: dict,
        model_id: str | None,
        ttl_s: int,
        persist: bool = True,
    ) -> CacheEntry:
        vec = await self.embedder.embed(query)
        numbers, negated = discriminators(query)
        now = self.clock()
        entry = CacheEntry(
            id=str(uuid.uuid4()), team_id=team_id, scope=scope, embedder=self.embedder.name,
            text_hash=text_hash(query), query_text=query, vec=vec, response=response,
            model_id=model_id, created_at=now, expires_at=now + ttl_s,
            numbers=numbers, negated=negated,
        )
        evicted = self._insert(entry)
        if persist:
            spawn(self._persist(entry, evicted))
        return entry

    def _insert(self, entry: CacheEntry) -> list[CacheEntry]:
        key = (entry.team_id, entry.scope)
        evicted: list[CacheEntry] = []
        old = self._exact.get((entry.team_id, entry.scope, entry.text_hash))
        if old is not None:  # same question stored again: replace, never duplicate
            self._remove(old)
            evicted.append(old)
        self._buckets.setdefault(key, []).append(entry)
        self._exact[(entry.team_id, entry.scope, entry.text_hash)] = entry
        self._matrix.pop(key, None)
        team = self._per_team.setdefault(entry.team_id, [])
        team.append(entry)
        while len(team) > self.max_per_team:
            oldest = team[0]
            self._remove(oldest)
            evicted.append(oldest)
        return evicted

    def _remove(self, entry: CacheEntry) -> None:
        key = (entry.team_id, entry.scope)
        bucket = self._buckets.get(key, [])
        if entry in bucket:
            bucket.remove(entry)
        if not bucket:
            self._buckets.pop(key, None)
        self._exact.pop((entry.team_id, entry.scope, entry.text_hash), None)
        self._matrix.pop(key, None)
        team = self._per_team.get(entry.team_id, [])
        if entry in team:
            team.remove(entry)

    def clear_team(self, team_id: str) -> None:
        for entry in list(self._per_team.get(team_id, [])):
            self._remove(entry)

    # ------------------------------------------------------------ persistence
    async def _persist(self, entry: CacheEntry, evicted: list[CacheEntry]) -> None:
        async with get_database_engine().begin() as conn:
            if evicted:
                await conn.execute(
                    text("delete from cache_entries where id = any(cast(:ids as uuid[]))"),
                    {"ids": [e.id for e in evicted]},
                )
            await conn.execute(
                text(
                    "insert into cache_entries (id, team_id, scope, embedder, text_hash, query_text, "
                    "embedding, response, model_id, created_at, expires_at) values "
                    "(cast(:id as uuid), cast(:t as uuid), :s, :e, :h, :q, :v, cast(:r as jsonb), :m, "
                    "to_timestamp(:c), to_timestamp(:x))"
                ),
                {
                    "id": entry.id, "t": entry.team_id, "s": entry.scope, "e": entry.embedder,
                    "h": entry.text_hash, "q": entry.query_text, "v": entry.vec.tobytes(),
                    "r": json.dumps(entry.response), "m": entry.model_id,
                    "c": entry.created_at, "x": entry.expires_at,
                },
            )

    async def warm(self, limit: int = 5000) -> int:
        """Load live entries of the current embedder from Postgres (newest first)."""
        async with get_database_engine().begin() as conn:
            await conn.execute(text("delete from cache_entries where expires_at < now()"))
            rows = (
                await conn.execute(
                    text(
                        "select id::text, team_id::text, scope, embedder, text_hash, query_text, embedding, "
                        "response, model_id, extract(epoch from created_at), extract(epoch from expires_at) "
                        "from cache_entries where embedder = :e order by created_at desc limit :n"
                    ),
                    {"e": self.embedder.name, "n": limit},
                )
            ).all()
        for r in reversed(rows):  # oldest first, so eviction order stays correct
            numbers, negated = discriminators(r[5])
            self._insert(
                CacheEntry(
                    id=r[0], team_id=r[1], scope=r[2], embedder=r[3], text_hash=r[4], query_text=r[5],
                    vec=np.frombuffer(bytes(r[6]), dtype=np.float32).copy(),
                    response=r[7] if isinstance(r[7], dict) else json.loads(r[7]),
                    model_id=r[8], created_at=float(r[9]), expires_at=float(r[10]),
                    numbers=numbers, negated=negated,
                )
            )
        return len(rows)
