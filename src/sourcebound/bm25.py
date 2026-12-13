"""Okapi BM25 over the chunks stored in SQLite.

The index is rebuilt from SQLite after every ingest or delete. The sample
handbook is small enough that this is simpler than keeping a second file in
sync. Scores are not comparable to cosine similarity; fusion uses rank only.

    IDF(t) = log(1 + (N - n_t + 0.5) / (n_t + 0.5))
    score = sum_t IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))

k1 = 1.5, b = 0.75. Each query term is counted once. A query that shares no
terms with the index returns nothing.
"""

from __future__ import annotations

import math
from collections import Counter

from sourcebound.textutil import tokens
from sourcebound.types import Chunk


class BM25Index:
    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.ids: list[str] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        doc_freq: Counter[str] = Counter()
        for index, chunk in enumerate(chunks):
            counts = Counter(tokens(chunk.text))
            self.ids.append(chunk.chunk_id)
            length = sum(counts.values())
            self.doc_len.append(length)
            for term, freq in counts.items():
                self.postings.setdefault(term, []).append((index, freq))
                doc_freq[term] += 1
        self.n = len(chunks)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.idf = {
            term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        if limit < 1 or self.n == 0:
            return []
        query_terms = set(tokens(query))
        if not query_terms:
            return []
        scores: dict[int, float] = {}
        for term in query_terms:
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for index, freq in postings:
                denom = freq + self.k1 * (1.0 - self.b + self.b * self.doc_len[index] / self.avgdl)
                scores[index] = scores.get(index, 0.0) + idf * (freq * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], self.ids[pair[0]]))
        return [(self.ids[index], score) for index, score in ranked[:limit]]
