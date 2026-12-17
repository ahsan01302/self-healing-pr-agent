"""Pluggable embeddings plus a deterministic, dependency-free hashing embedder."""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Protocol

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


class Embedder(Protocol):
    """Anything that maps texts to fixed-size dense vectors."""

    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def tokenize(text: str) -> list[str]:
    """Lowercased identifiers plus their snake_case / camelCase sub-words."""
    out: list[str] = []
    for word in _WORD.findall(text):
        lowered = word.lower()
        out.append(lowered)
        parts = [p.lower() for seg in word.split("_") for p in _CAMEL.findall(seg)]
        out.extend(p for p in parts if p != lowered)
    return out


def _bucket(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "little")
    return value % dim, (1.0 if (value >> 63) & 1 else -1.0)


class HashingEmbedder:
    """Signed feature hashing over sub-word tokens and character trigrams (L2-normalised)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        tokens = tokenize(text)
        grams = [f"#{t[i:i + 3]}" for t in tokens if len(t) > 3 for i in range(len(t) - 2)]
        return tokens + grams

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for feature in self._features(text):
                index, sign = _bucket(feature, self.dim)
                vec[index] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            vectors.append([v / norm for v in vec] if norm else vec)
        return vectors
