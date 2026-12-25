import numpy as np
import pytest

from app.services.cache import SemanticCache, discriminators, last_user_text, make_scope, normalise_text
from app.services.embedder import HashEmbedder


class FakeEmbedder:
    """Maps chosen texts to chosen vectors so thresholds can be tested exactly."""

    name = "fake"

    def __init__(self, table):
        self.table = {normalise_text(k): np.asarray(v, dtype=np.float32) for k, v in table.items()}
        self.calls = 0

    async def embed(self, text):
        self.calls += 1
        v = self.table[normalise_text(text)]
        return v / np.linalg.norm(v)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def vec(angle_deg):
    a = np.deg2rad(angle_deg)
    return [float(np.cos(a)), float(np.sin(a))]


RESP = {"choices": [{"message": {"content": "answer"}}]}


async def make(table, **kw):
    emb = FakeEmbedder(table)
    return SemanticCache(emb, clock=kw.pop("clock", Clock()), **kw), emb


async def test_similar_question_hits_and_dissimilar_misses():
    cache, _ = await make({"qa": vec(0), "qb": vec(10), "qc": vec(60)})  # cos(10deg)=0.985, cos(60deg)=0.5
    await cache.store("t", "s", "qa", RESP, "m", 60, persist=False)
    hit = await cache.lookup("t", "s", "qb", 0.95)
    assert hit and not hit.exact and 0.98 < hit.similarity < 0.99
    assert await cache.lookup("t", "s", "qc", 0.95) is None


async def test_threshold_is_respected_and_per_call():
    cache, _ = await make({"a": vec(0), "b": vec(20)})  # cos = 0.94
    await cache.store("t", "s", "a", RESP, "m", 60, persist=False)
    assert await cache.lookup("t", "s", "b", 0.95) is None
    assert await cache.lookup("t", "s", "b", 0.90) is not None


async def test_teams_never_see_each_others_entries():
    cache, _ = await make({"q": vec(0)})
    await cache.store("team-a", "s", "q", RESP, "m", 60, persist=False)
    assert await cache.lookup("team-b", "s", "q", 0.5) is None
    assert await cache.lookup("team-a", "s", "q", 0.5) is not None


async def test_different_scope_never_matches_even_for_identical_text():
    cache, _ = await make({"q": vec(0)})
    await cache.store("t", "scope-1", "q", RESP, "m", 60, persist=False)
    assert await cache.lookup("t", "scope-2", "q", 0.0) is None


async def test_exact_text_hits_without_embedding():
    cache, emb = await make({"hello": vec(0)})
    await cache.store("t", "s", "Hello?", RESP, "m", 60, persist=False)
    calls = emb.calls
    hit = await cache.lookup("t", "s", "  hello  ", 0.99)
    assert hit and hit.exact and emb.calls == calls  # no embedding computed


async def test_empty_scope_skips_embedding():
    cache, emb = await make({"q": vec(0)})
    assert await cache.lookup("t", "s", "q", 0.9) is None and emb.calls == 0


async def test_numbers_and_negation_block_near_duplicates():
    cache, _ = await make({
        "refund order 1234": vec(0), "refund order 5678": vec(1),
        "can i cancel": vec(0), "can i not cancel": vec(1),
    })
    await cache.store("t", "s", "refund order 1234", RESP, "m", 60, persist=False)
    await cache.store("t", "s2", "can i cancel", RESP, "m", 60, persist=False)
    assert await cache.lookup("t", "s", "refund order 5678", 0.9) is None  # cos ~0.9998
    assert await cache.lookup("t", "s2", "can i not cancel", 0.9) is None


async def test_ttl_expiry():
    clock = Clock()
    cache, _ = await make({"q": vec(0), "r": vec(1)}, clock=clock)
    await cache.store("t", "s", "q", RESP, "m", ttl_s=10, persist=False)
    clock.now += 9
    assert await cache.lookup("t", "s", "q", 0.9) is not None
    clock.now += 2
    assert await cache.lookup("t", "s", "q", 0.9) is None
    assert await cache.lookup("t", "s", "r", 0.9) is None


async def test_per_team_cap_evicts_oldest_and_isolated_from_other_teams():
    table = {f"q{i}": vec(i * 30) for i in range(4)}
    cache, _ = await make(table, max_per_team=2)
    await cache.store("other", "s", "q0", RESP, "m", 60, persist=False)
    for i in range(3):
        await cache.store("t", "s", f"q{i}", RESP, "m", 60, persist=False)
    assert await cache.lookup("t", "s", "q0", 0.99) is None  # oldest evicted
    assert await cache.lookup("t", "s", "q2", 0.99) is not None
    assert await cache.lookup("other", "s", "q0", 0.99) is not None


async def test_storing_the_same_question_twice_replaces_it():
    cache, _ = await make({"q": vec(0)})
    await cache.store("t", "s", "q", {"v": 1}, "m", 60, persist=False)
    await cache.store("t", "s", "Q ", {"v": 2}, "m", 60, persist=False)
    assert cache.size() == 1 and (await cache.lookup("t", "s", "q", 0.9)).response == {"v": 2}


async def test_entries_from_another_embedder_are_ignored():
    cache, _ = await make({"q": vec(0)})
    await cache.store("t", "s", "q", RESP, "m", 60, persist=False)
    cache.embedder = FakeEmbedder({"q": vec(0)})
    cache.embedder.name = "other-model"
    assert await cache.lookup("t", "s", "q", 0.1) is None


def test_discriminators():
    assert discriminators("Order 1234 and ४५६") == (frozenset({"1234", "456"}), False)
    assert discriminators("I don't want it")[1] and discriminators("मुझे नहीं चाहिए")[1]
    assert not discriminators("I want it")[1]


def test_scope_depends_on_everything_but_the_last_message():
    base = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"}], "max_tokens": 10}
    same = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q2"}], "max_tokens": 10, "stream": True}
    assert make_scope("auto", base) == make_scope("auto", same)
    assert make_scope("auto", base) != make_scope("gpt", base)
    assert make_scope("auto", base) != make_scope("auto", {**base, "max_tokens": 11})
    assert make_scope("auto", base) != make_scope("auto", {**base, "temperature": 0.9})
    other_system = {**base, "messages": [{"role": "system", "content": "different"}, base["messages"][1]]}
    assert make_scope("auto", base) != make_scope("auto", other_system)


def test_last_user_text_rules():
    assert last_user_text([{"role": "user", "content": "hi"}]) == "hi"
    assert last_user_text([{"role": "user", "content": [{"type": "text", "text": "hi"}]}]) == "hi"
    assert last_user_text([{"role": "assistant", "content": "hi"}]) is None
    assert last_user_text([{"role": "user", "content": "  "}]) is None
    assert last_user_text([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url"}]}]) is None


async def test_hash_embedder_is_deterministic_normalised_and_lexically_sensible():
    e = HashEmbedder()
    a, b, c = await e.embed("What is the capital of France?"), await e.embed("what is the capital of france"), await e.embed("How do I bake bread at home")
    assert np.allclose(np.linalg.norm(a), 1.0) and float(a @ b) > 0.99 and float(a @ c) < 0.5
    assert np.array_equal(a, await e.embed("What is the capital of France?"))
