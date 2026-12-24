"""Checks on the downloaded PDFs. Skipped when they haven't been downloaded."""
from pathlib import Path

import pytest
from pypdf import PdfReader

from download_documents import read_manifest

ROOT = Path(__file__).resolve().parent.parent
ROWS = read_manifest(ROOT / "data" / "documents.csv")


@pytest.mark.parametrize("row", ROWS, ids=[row["doc_id"] for row in ROWS])
def test_pdf_opens_with_expected_pages_and_text(row):
    path = ROOT / "data" / "raw" / row["filename"]
    if not path.exists():
        pytest.skip("not downloaded")
    reader = PdfReader(path)
    assert len(reader.pages) == int(row["pages"])
    # Some text on an early page shows the PDF isn't only scanned images.
    assert any(len(reader.pages[i].extract_text() or "") > 200 for i in range(min(5, len(reader.pages))))
