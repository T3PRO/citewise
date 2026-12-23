"""Embedding back ends: a real one, and a dependency-free one for tests and offline use."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .text import STOPWORDS, stem, words

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    name: str

    def documents(self, texts: Sequence[str]) -> Vectors: ...

    def query(self, text: str) -> Vectors: ...


class HashEmbedder:
    """Hashes words and character trigrams into a fixed vector. It has no idea of meaning."""

    def __init__(self, size: int = 512) -> None:
        self.size = size
        self.name = f"hash-{size}"

    def documents(self, texts: Sequence[str]) -> Vectors:
        return np.stack([self.query(t) for t in texts]) if texts else np.zeros((0, self.size), "f4")

    def query(self, text: str) -> Vectors:
        vector = np.zeros(self.size, dtype=np.float32)
        for word in words(text):
            if word in STOPWORDS:
                continue
            root = stem(word)
            padded = f"^{root}$"
            self._add(vector, root, 1.0)
            for start in range(len(padded) - 2):
                self._add(vector, padded[start : start + 3], 0.3)
        length = float(np.linalg.norm(vector))
        return vector / length if length else vector

    def _add(self, vector: Vectors, feature: str, weight: float) -> None:
        digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
        vector[digest % self.size] += weight if digest >> 63 else -weight


class FastEmbedder:
    """BGE-small through ONNX Runtime: about 70 MB, runs on a laptop CPU."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model)

    def documents(self, texts: Sequence[str]) -> Vectors:
        return np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)

    def query(self, text: str) -> Vectors:
        return np.asarray(next(iter(self._model.query_embed(text))), dtype=np.float32)


def make_embedder(kind: str) -> Embedder:
    if kind == "hash":
        return HashEmbedder()
    if kind == "bge":
        return FastEmbedder()
    raise ValueError(f"unknown embedder {kind!r}, use 'bge' or 'hash'")
