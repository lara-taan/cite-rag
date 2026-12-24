from pathlib import Path

from download_documents import read_manifest

ROWS = read_manifest(Path(__file__).resolve().parent.parent / "data" / "documents.csv")


def test_ids_urls_and_filenames_are_unique():
    for column in ("doc_id", "url", "filename"):
        values = [row[column] for row in ROWS]
        assert len(values) == len(set(values))


def test_required_fields_are_filled():
    for row in ROWS:
        for column in ("title", "url", "filename", "permissions", "redistributable"):
            assert row[column], f"{row['doc_id']} has no {column}"
        assert row["language"] in {"en", "fr"}


def test_each_translated_pair_has_both_languages():
    pairs = {}
    for row in ROWS:
        if row["pair_id"]:
            pairs.setdefault(row["pair_id"], []).append(row["language"])
    assert pairs
    assert all(sorted(languages) == ["en", "fr"] for languages in pairs.values())
