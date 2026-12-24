import json
from pathlib import Path

import pytest

import build_test_set as b

QA = Path(__file__).resolve().parent.parent / "data" / "qa"


def make(qid, passages, doc="d1", kind="single", language="en"):
    return {"id": qid, "question": f"question {qid}", "relevant_passages": passages,
            "doc_id": doc, "type": kind, "language": language}


def test_quotes_match_across_line_breaks_and_case():
    passages = [{"norm": b.normalize("The model uses\nthe Adam optimizer.")}]
    assert b.passages_with("uses the  ADAM optimizer", passages) == passages
    assert b.passages_with("uses SGD", passages) == []


def test_questions_sharing_a_passage_are_grouped():
    qs = [make("a", ["p1"]), make("b", ["p2"]), make("c", ["p1", "p3"]), make("d", ["p3"]), make("e", [])]
    groups = sorted(sorted(qs[i]["id"] for i in g) for g in b.group_questions(qs))
    assert groups == [["a", "c", "d"], ["b"], ["e"]]


def test_split_keeps_groups_together_and_follows_the_share():
    qs = [make(f"q{i}", [f"p{i // 2}"], doc=f"d{i % 3}") for i in range(40)]
    groups = b.group_questions(qs)
    split = b.split_groups(qs, groups, dev_share=0.45, seed=42)
    for g in groups:
        assert len({split[i] for i in g}) == 1
    n_dev = sum(1 for s in split.values() if s == "dev")
    assert abs(n_dev - 0.45 * 40) <= 2
    assert split == b.split_groups(qs, groups, dev_share=0.45, seed=42)  # same seed, same split


def test_near_duplicates_are_found():
    qs = [{"id": "a", "question": "Which optimizer trains the CAERS model?"},
          {"id": "b", "question": "Which optimizer trains the CAERS recommender model?"},
          {"id": "c", "question": "How many reviews does the Amazon dataset contain?"}]
    assert [pair[:2] for pair in b.find_near_duplicates(qs)] == [("a", "b")]


def load(name):
    path = QA / f"{name}.jsonl"
    if not path.exists():
        pytest.skip("test set not built yet: run python src/build_test_set.py")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_built_test_set_has_no_leakage():
    dev, test = load("dev"), load("test")
    ids = [q["id"] for q in dev + test]
    assert len(ids) == len(set(ids))
    # The split is made on the evidence written in step 3, not on labels pooled later.
    written = lambda q: set(q["relevant_passages"]) - set(q.get("pooled_passages", []))
    dev_passages = {p for q in dev for p in written(q)}
    test_passages = {p for q in test for p in written(q)}
    assert not dev_passages & test_passages
    questions = [b.normalize(q["question"]) for q in dev + test]
    assert len(questions) == len(set(questions))


def test_built_test_set_matches_the_plan():
    questions = load("dev") + load("test")
    assert 100 <= len(questions) <= 150
    for q in questions:
        if q["type"] == "unanswerable":
            assert q["relevant_passages"] == [] and q["absent_terms"]
        else:
            assert q["relevant_passages"] and all(piece for piece in q["evidence_pieces"])
        if q["type"] == "multi":
            assert len(q["evidence_pieces"]) >= 2
    for split in ("dev", "test"):
        part = [q for q in questions if q["split"] == split]
        french = sum(q["language"] == "fr" for q in part) / len(part)
        assert 0.15 <= french <= 0.35
        assert any(q["type"] == "unanswerable" for q in part)


def test_pooled_labels_extend_the_right_piece():
    passages = [{"id": f"d1-{i}", "doc_id": "d1", "norm": n} for i, n in enumerate(["first fact", "second fact", "second fact again"])]
    q = {"slot": "s1", "relevant_passages": ["d1-0", "d1-1"], "evidence_pieces": [["d1-0"], ["d1-1"]]}
    judgements = [{"slot": "s1", "passage_id": "d1-2", "relevant": "1", "piece": "1", "quote": "second fact again"},
                  {"slot": "s1", "passage_id": "d1-0", "relevant": "0", "piece": "", "quote": ""}]
    assert b.add_pooled_labels([q], judgements, passages) == []
    assert q["evidence_pieces"] == [["d1-0"], ["d1-1", "d1-2"]] and q["pooled_passages"] == ["d1-2"]
