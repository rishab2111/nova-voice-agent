"""Text embedders. FastEmbedder runs BAAI/bge-small-en-v1.5 on ONNX Runtime
(~5 ms per query on CPU, no PyTorch). HashEmbedder is a deterministic,
dependency-free stand-in for tests and CI."""

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...  # (n, dim), L2-normalised

    def embed_query(self, text: str) -> np.ndarray: ...  # (dim,), L2-normalised


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.maximum(norms, 1e-12)).astype(np.float32)


class FastEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", cache_dir: str = "models/fastembed"):
        from fastembed import TextEmbedding

        self._m = TextEmbedding(model, cache_dir=cache_dir)
        self.dim = len(next(iter(self._m.embed(["warm up"]))))

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.array(list(self._m.embed(texts, batch_size=32))))

    def embed_query(self, text: str) -> np.ndarray:
        # bge uses an instruction prefix for queries; fastembed applies it in query_embed.
        return _normalise(np.array(next(iter(self._m.query_embed(text)))))


class HashEmbedder:
    """Bag-of-words feature hashing. Not semantic, but stable and fast."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"\w+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "little")
            v[h % self.dim] += 1.0
        return v

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vec(text)[None])[0]
