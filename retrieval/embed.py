"""Embedders. Customer text is embedded on this machine and never sent to an embedding service.

The default is a deterministic stub (hashed character n-grams), which needs nothing installed and is what
the tests and the demo use. A sentence-transformers model can be used instead when that package is
installed; nothing here installs it. Vectors are L2 normalised, so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
import math
from array import array
from typing import Protocol, Sequence


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def normalise_vector(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def pack(vec: Sequence[float]) -> bytes:
    """A vector as float32 bytes, the way the store keeps it."""
    return array("f", vec).tobytes()


def unpack(blob: bytes) -> list[float]:
    values = array("f")
    values.frombytes(blob)
    return values.tolist()


class StubEmbedder:
    """Hashed character n-grams into a fixed number of dimensions, then L2 normalised.

    Texts that share spelling land near each other, which is enough to exercise every code path. It does not
    understand meaning, so it says nothing about how a real model would behave.
    """

    def __init__(self, dim: int = 256, ngrams: tuple[int, ...] = (3, 4)) -> None:
        self.dim = dim
        self.ngrams = ngrams
        self.name = f"stub-ngram-{dim}"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        padded = f" {' '.join(text.lower().split())} "
        vec = [0.0] * self.dim
        for n in self.ngrams:
            for i in range(len(padded) - n + 1):
                digest = hashlib.blake2b(padded[i:i + n].encode(), digest_size=8).digest()
                h = int.from_bytes(digest, "big")
                vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return normalise_vector(vec)


class SentenceTransformerEmbedder:
    """Optional. Loads a sentence-transformers model from a local cache or a name, in this process."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # not a dependency of this repo
        except ImportError as e:
            raise RuntimeError("sentence-transformers is not installed; use the stub embedder or "
                               "install the package yourself") from e
        self._model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [[float(x) for x in v] for v in vectors]


def make_embedder(spec: str) -> Embedder:
    """`stub` or `stub:512` or `st:<model name>`."""
    kind, _, arg = spec.partition(":")
    if kind == "stub":
        return StubEmbedder(int(arg)) if arg else StubEmbedder()
    if kind == "st":
        return SentenceTransformerEmbedder(arg) if arg else SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {spec!r}; use stub, stub:<dim> or st:<model>")
