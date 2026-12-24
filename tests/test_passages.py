"""Checks on the pipeline's output. Skipped until src/process_documents.py has run."""
import csv
import json
from pathlib import Path

import pytest

from download_documents import read_manifest

ROOT = Path(__file__).resolve().parent.parent
PASSAGES = ROOT / "data" / "processed" / "passages.jsonl"
DOCS = {row["doc_id"]: row for row in read_manifest(ROOT / "data" / "documents.csv")}


@pytest.fixture(scope="module")
def passages():
    if not PASSAGES.exists():
        pytest.skip("passages not built yet")
    with open(PASSAGES, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_ids_are_unique(passages):
    ids = [p["id"] for p in passages]
    assert len(ids) == len(set(ids))


def test_every_document_has_passages(passages):
    assert {p["doc_id"] for p in passages} == set(DOCS)


def test_fields_are_consistent(passages):
    for p in passages:
        assert p["n_words"] == len(p["text"].split()), p["id"]
        assert 1 <= p["page_start"] <= p["page_end"] <= int(DOCS[p["doc_id"]]["pages"]), p["id"]
        assert isinstance(p["show_in_demo"], bool)


def test_no_passage_is_far_above_the_target(passages):
    assert max(p["n_words"] for p in passages) <= 250 + 50 + 40


def test_third_party_decisions_are_valid():
    with open(ROOT / "data" / "third_party.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            assert row["doc_id"] in DOCS
            assert row["decision"] in {"show", "hide_in_demo"}
            first, last = (int(n) for n in row["pages"].split("-"))
            assert 1 <= first <= last <= int(DOCS[row["doc_id"]]["pages"])
