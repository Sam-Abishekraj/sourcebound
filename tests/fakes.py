"""Stand-ins so tests never download a model."""

from __future__ import annotations

import hashlib


class FakeEmbedder:
    dim = 8

    def __init__(self, model_name: str = "fake") -> None:
        self.model_name = model_name

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [byte / 255 for byte in digest[: self.dim]]


class FakeReranker:
    def __init__(self, model_name: str = "fake") -> None:
        self.model_name = model_name

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        query_terms = set(query.lower().split())
        scores = []
        for text in texts:
            terms = set(text.lower().split())
            scores.append(float(len(query_terms & terms)))
        return scores
