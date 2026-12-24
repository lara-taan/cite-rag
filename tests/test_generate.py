import json
from pathlib import Path

import pytest

from generate import REFUSAL, build_messages, detect_language, parse_answer

QA = Path(__file__).resolve().parent.parent / "data" / "qa"


def test_citations_are_attached_to_their_sentence():
    a = parse_answer("It uses Adam [2]. The rate is 0.01. [1]", 3)
    assert [(s["text"], s["citations"]) for s in a["sentences"]] == [("It uses Adam.", [2]), ("The rate is 0.01.", [1])]
    assert not a["refused"] and a["invalid_citations"] == 0


def test_citations_to_missing_passages_are_dropped_and_counted():
    a = parse_answer("It uses Adam [1, 7].", 3)
    assert a["sentences"][0]["citations"] == [1] and a["invalid_citations"] == 1


def test_a_sentence_without_citation_is_kept_with_an_empty_list():
    assert parse_answer("It uses Adam.", 3)["sentences"] == [{"text": "It uses Adam.", "citations": []}]


def test_a_pointer_sentence_gives_its_citation_to_the_fact_before_it():
    a = parse_answer("It uses Adam. This is mentioned in passage [2].", 3)
    assert a["sentences"] == [{"text": "It uses Adam.", "citations": [2]}]
    assert len(parse_answer("It uses Adam [1]. It is used in training [2].", 3)["sentences"]) == 2


def test_refusal():
    assert parse_answer(REFUSAL, 3)["refused"] and parse_answer("", 3)["refused"]


def test_refusals_written_in_prose_are_recognised():
    assert parse_answer("The report does not provide the cost [1].", 3)["refused"]
    assert parse_answer("C'est Adam. Le taux n'est pas spécifié dans les passages [1].", 3)["refused"]
    assert not parse_answer("The strategies are not documented by the authors [1].", 3)["refused"]


def test_passages_are_numbered_from_one():
    user = build_messages("Q?", "fr", [{"title": "T1", "text": "a"}, {"title": "T2", "text": "b"}])[1]["content"]
    assert '[1] From "T1"' in user and '[2] From "T2"' in user and "Answer in French." in user


@pytest.mark.parametrize("split", ["dev"])
def test_language_is_detected(split):
    questions = [json.loads(line) for line in open(QA / f"{split}.jsonl", encoding="utf-8")]
    assert [q["id"] for q in questions if detect_language(q["question"]) != q["language"]] == []
