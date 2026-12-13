from sourcebound.bm25 import BM25Index
from sourcebound.types import Chunk


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(chunk_id, chunk_id, "Title", "source", "md", "Section", 0, text)


def test_bm25_ranks_the_chunk_that_shares_query_terms():
    index = BM25Index(
        [
            _chunk("leave", "Full-time employees accrue 18 working days of annual leave per year."),
            _chunk("door", "The office door opens with a badge."),
        ]
    )
    hits = index.search("annual leave days", limit=2)
    assert [item_id for item_id, _ in hits] == ["leave"]
    assert hits[0][1] > 0


def test_bm25_ignores_a_query_with_only_stopwords():
    index = BM25Index([_chunk("leave", "Employees accrue annual leave.")])
    assert index.search("what is the", limit=5) == []
