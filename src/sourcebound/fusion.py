"""Reciprocal rank fusion.

Dense cosine and BM25 are not on the same scale, so adding them needs weights
I would have to tune. RRF only uses rank. A document that both retrievers
like rises, and a document only one of them found is still kept.

    score(d) = sum over lists  1 / (k + rank_d)

k = 60 is the usual constant from Cormack, Clarke, and Buettcher (2009).
A duplicate id inside a single list counts once, at its best rank.
Ties break by id so the order is stable.
"""

from __future__ import annotations


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    if k < 1:
        raise ValueError("rrf k must be >= 1")
    scores: dict[str, float] = {}
    for ranking in rankings:
        unique: list[str] = []
        seen: set[str] = set()
        for item_id in ranking:
            if item_id in seen:
                continue
            seen.add(item_id)
            unique.append(item_id)
        for rank, item_id in enumerate(unique, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return ordered
