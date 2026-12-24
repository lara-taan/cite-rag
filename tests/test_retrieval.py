from retrieval import fuse, reorder_top


def test_fusion_rewards_passages_found_by_both_methods():
    # b: 1/61 + 1/62; a: 1/61; c: 1/62
    assert fuse([["a", "b"], ["b", "c"]], rrf_k=60, depth=10) == ["b", "a", "c"]


def test_fusion_ignores_passages_below_the_depth():
    assert fuse([["a", "b"], ["c", "b"]], rrf_k=60, depth=1) == ["a", "c"]


def test_reranking_only_changes_the_scored_passages():
    assert reorder_top(["a", "b", "c", "d"], {"a": 0.1, "b": 0.9}) == ["b", "a", "c", "d"]
