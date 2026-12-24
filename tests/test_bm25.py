import math

import pytest

from bm25 import BM25, tokenize

PASSAGES = [{"id": "p1", "text": "cat dog"},
            {"id": "p2", "text": "cat cat bird fish"},
            {"id": "p3", "text": "tree house"}]


def test_scores_match_a_hand_calculation():
    # 3 passages of 2, 4 and 2 words: mean length 8/3. "cat" is in 2 of 3 passages:
    # idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln(1.6) = 0.4700
    # With k1 = 1.2 and b = 0.75:
    # p1: penalty = 0.25 + 0.75 * 2 / (8/3) = 0.8125; 1 * 2.2 / (1 + 0.975)  = 1.1139; score 0.5236
    # p2: penalty = 0.25 + 0.75 * 4 / (8/3) = 1.375;  2 * 2.2 / (2 + 1.65)   = 1.2055; score 0.5666
    result = BM25(PASSAGES, k1=1.2, b=0.75, stem=False).search("cat")
    assert [pid for pid, _ in result] == ["p2", "p1"]
    assert dict(result) == pytest.approx({"p2": 0.5666, "p1": 0.5236}, abs=1e-4)


def test_rare_words_weigh_more_and_unknown_words_are_ignored():
    engine = BM25(PASSAGES, k1=1.2, b=0.75, stem=False)
    assert engine.idf("dog") == pytest.approx(math.log(1 + 2.5 / 1.5))
    assert engine.idf("dog") > engine.idf("cat")
    assert engine.search("zebra") == []
    assert engine.search("cat zebra") == engine.search("cat")
    assert len(engine.search("cat", k=1)) == 1


def test_tokenize_drops_english_and_french_stop_words_and_stems():
    assert tokenize("The labelling of images", stem=False) == ["labelling", "images"]
    assert tokenize("Quelle est la précision de l'approche ?", stem=False) == ["précision", "approche"]
    assert tokenize("labelling", stem=True) == tokenize("labelled", stem=True)
