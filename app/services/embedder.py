"""Text -> vector, behind a tiny interface so the cache does not care where vectors come
from.

FastEmbedder   a real sentence-embedding model (BAAI/bge-small-en-v1.5, ~130 MB, runs on
               CPU through ONNX, no GPU and no paid API). Understands paraphrase.
HashEmbedder   offline and dependency-free: hashes word and character n-grams into a
               fixed-size vector. Only lexical overlap, so "capital of France" and
               "France's capital city" score high but real paraphrases do not. It is the
               test double and the fallback when the model cannot be loaded.

Every vector is L2-normalised, so cosine similarity is a plain dot product.
The embedder's `name` is stored with each cache entry and entries are only ever compared
with vectors from the same embedder (similarity scales differ between models).
"""

import asyncio
import hashlib
import logging
import re
from typing import Protocol

import numpy as np

logger = logging.getLogger("tomato.embedder")


class Embedder(Protocol):
    name: str

    async def embed(self, text: str) -> np.ndarray: ...


def _normalise(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)


class HashEmbedder:
    name = "hash-v1"
    DIM = 512

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"\w+", text.casefold())
        feats = [f"w:{w}" for w in words]
        feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
        for w in words:
            padded = f"^{w}$"
            feats += [f"c:{padded[i:i + 3]}" for i in range(max(1, len(padded) - 2))]
        return feats

    async def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.DIM, dtype=np.float32)
        for feat in self._features(text):
            digest = hashlib.blake2b(feat.encode(), digest_size=8).digest()
            h = int.from_bytes(digest, "big")
            vec[h % self.DIM] += 1.0 if (h >> 63) & 1 else -1.0  # signed hashing trick
        return _normalise(vec)


class FastEmbedder:
    """Loads lazily on first use; inference runs in a worker thread so the event loop
    (and every other request) is never blocked by CPU work."""

    def __init__(self, model_name: str) -> None:
        self.name = f"fastembed:{model_name}"
        self._model_name = model_name
        self._model = None
        self._lock = asyncio.Lock()

    def _load(self):
        from fastembed import TextEmbedding

        return TextEmbedding(self._model_name)

    async def ensure_loaded(self) -> None:
        async with self._lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load)

    async def embed(self, text: str) -> np.ndarray:
        await self.ensure_loaded()
        vectors = await asyncio.to_thread(lambda: list(self._model.embed([text])))
        return _normalise(np.asarray(vectors[0], dtype=np.float32))


async def build_embedder(kind: str, model_name: str) -> Embedder:
    """Pick the embedder. A model that fails to load degrades to HashEmbedder with a
    loud warning instead of taking the gateway down."""
    if kind == "hash":
        return HashEmbedder()
    try:
        embedder = FastEmbedder(model_name)
        await embedder.ensure_loaded()
        return embedder
    except Exception:
        logger.exception("could not load embedding model %r; falling back to hashing", model_name)
        return HashEmbedder()
