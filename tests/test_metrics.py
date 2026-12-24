import metrics

SINGLE = {"type": "single", "relevant_passages": ["a", "b"], "evidence_pieces": [["a", "b"]]}
MULTI = {"type": "multi", "relevant_passages": ["a", "b", "c"], "evidence_pieces": [["a", "b"], ["c"]]}


def test_single_recall_needs_any_relevant_passage():
    assert metrics.recall_at_k(["x", "b", "a"], SINGLE, 1) == 0
    assert metrics.recall_at_k(["x", "b", "a"], SINGLE, 2) == 1


def test_multi_recall_counts_pieces_not_passages():
    assert metrics.recall_at_k(["a", "b", "x"], MULTI, 3) == 0.5  # a and b are the same piece
    assert metrics.recall_at_k(["a", "x", "c"], MULTI, 3) == 1


def test_reciprocal_rank():
    assert metrics.reciprocal_rank(["x", "b", "a"], SINGLE) == 0.5
    assert metrics.reciprocal_rank(["x", "y"], SINGLE) == 0


def test_summary_averages_over_questions():
    rows = [{"ranked": ["a"], "question": SINGLE}, {"ranked": ["x", "a"], "question": MULTI}]
    assert metrics.summarize(rows, [1, 2]) == {"n": 2, "recall@1": 0.5, "recall@2": 0.75, "mrr": 0.75}


def test_bootstrap_interval_contains_the_mean_and_is_repeatable():
    low, high = metrics.bootstrap_interval([0, 1] * 20, seed=42)
    assert low < 0.5 < high
    assert [low, high] == metrics.bootstrap_interval([0, 1] * 20, seed=42)
    assert metrics.bootstrap_interval([1, 1, 1], seed=42) == [1, 1]
