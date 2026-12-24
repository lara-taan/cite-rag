"""Step 2a: extract the raw text of every PDF page.

Run from the project root:  python src/extract_pages.py

Writes one JSON line per page to data/interim/pages/<doc_id>.jsonl:
    {"doc_id": ..., "page": 1, "extractor": "pdfminer", "text": ...}
Pages are numbered from 1 as in a PDF viewer, so citations can be checked.

We use pdfminer.six rather than pypdf: on 4 of our 10 PDFs pypdf drops the
spaces between words ("Somesupervisedorsemi-supervised..."), which pdfminer.six
avoids because it places spaces from the gaps between characters.
pdfminer.six, however, reads rotated (landscape) tables one character at a
time; on those pages, detected by a very high share of one-character tokens,
we use pypdf's text instead.
Extraction is slow (about a second per page), so its output is saved and the
later steps reuse it.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextContainer
from pypdf import PdfReader

from download_documents import read_manifest

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "interim" / "pages"
ROTATED_TEXT_SHARE = 0.9  # share of one-character tokens that marks rotated text


def page_texts(pdf_path):
    """Yield (page_number, text) for each page, in reading order."""
    for number, layout in enumerate(extract_pages(pdf_path), start=1):
        text = "".join(element.get_text() for element in layout if isinstance(element, LTTextContainer))
        yield number, text


def looks_rotated(text):
    tokens = text.split()
    return len(tokens) >= 20 and sum(len(t) == 1 for t in tokens) / len(tokens) >= ROTATED_TEXT_SHARE


def extract(row):
    pdf_path = RAW_DIR / row["filename"]
    fallback = PdfReader(pdf_path)
    out_path = OUT_DIR / f"{row['doc_id']}.jsonl"
    count = fallbacks = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for number, text in page_texts(pdf_path):
            extractor = "pdfminer"
            if looks_rotated(text):
                text, extractor = fallback.pages[number - 1].extract_text() or "", "pypdf"
                fallbacks += 1
            record = {"doc_id": row["doc_id"], "page": number, "extractor": extractor, "text": text}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count = number
    return row["doc_id"], count, fallbacks


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(ROOT / "data" / "documents.csv")
    # Each PDF is independent, so extract several at once (one process per CPU thread).
    with ProcessPoolExecutor(max_workers=4) as pool:
        for doc_id, pages, fallbacks in pool.map(extract, rows):
            print(f"{doc_id}: {pages} pages, {fallbacks} read with pypdf (rotated text)", flush=True)


if __name__ == "__main__":
    main()
