from pathlib import Path

from download_documents import read_manifest

ROWS = read_manifest(Path(__file__).resolve().parent.parent / "data" / "documents.csv")

# Licences that allow showing passages in a public demo, with attribution.
ALLOWED_LICENCES = {"CC BY 4.0", "CC BY-SA 4.0", "CC0 1.0"}


def test_ids_urls_and_filenames_are_unique():
    for column in ("doc_id", "url", "filename"):
        values = [row[column] for row in ROWS]
        assert len(values) == len(set(values))


def test_required_fields_are_filled():
    for row in ROWS:
        for column in ("title", "author", "document_date", "item_url", "url", "md5", "licence_url"):
            assert row[column], f"{row['doc_id']} has no {column}"
        assert row["language"] == "en"
        assert len(row["md5"]) == 32


def test_only_open_licences_and_nothing_in_the_public_repo():
    for row in ROWS:
        assert row["licence"] in ALLOWED_LICENCES, row["doc_id"]
        assert row["in_public_repo"] == "no", row["doc_id"]
