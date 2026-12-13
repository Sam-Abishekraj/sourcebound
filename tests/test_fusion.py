from sourcebound.fusion import reciprocal_rank_fusion


def test_document_in_both_lists_ranks_first():
    fused = reciprocal_rank_fusion([["a", "b"], ["a", "c"]], k=60)
    assert [item_id for item_id, _ in fused][0] == "a"
    assert {item_id for item_id, _ in fused} == {"a", "b", "c"}


def test_score_uses_rank_and_k():
    fused = reciprocal_rank_fusion([["a"], ["a"]], k=60)
    assert fused == [("a", 1 / 61 + 1 / 61)]
    smaller_k = reciprocal_rank_fusion([["a"], ["a"]], k=1)
    assert smaller_k[0][1] > fused[0][1]


def test_duplicate_in_one_list_counts_once():
    fused = reciprocal_rank_fusion([["a", "a", "b"]], k=60)
    scores = dict(fused)
    assert scores["a"] == 1 / 61
    assert scores["b"] == 1 / 62


def test_ties_break_by_id():
    fused = reciprocal_rank_fusion([["b"], ["a"]], k=60)
    assert [item_id for item_id, _ in fused] == ["a", "b"]


def test_empty_rankings():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_k_must_be_positive():
    try:
        reciprocal_rank_fusion([["a"]], k=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
