import asyncio
import hashlib
import math
import re
import threading

from nimbus.common.settings import env

_TOKEN = re.compile(r"[0-9a-zа-яё]+")


class HashEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_name = f"hash-{dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            h = int(hashlib.md5(token[:6].encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class FastEmbedder:
    def __init__(self, model: str, dim: int):
        from fastembed import TextEmbedding

        self.dim = dim
        self.model_name = model
        self._model = TextEmbedding(model, cache_dir=env("FASTEMBED_CACHE_PATH"))
        self._lock = threading.Lock()

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return [v.tolist() for v in self._model.embed(texts)]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, texts)


def make_embedder(model: str, dim: int):
    if env("EMBEDDER", "fastembed") == "hash":
        return HashEmbedder(dim)
    return FastEmbedder(model, dim)
